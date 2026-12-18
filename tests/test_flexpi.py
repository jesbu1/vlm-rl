"""Flex-π steering math (vlmrl/flexpi/steer.py) and the LIBERO move helpers on CPU, with a toy velocity field in place
of the model (Flex-π itself is not needed)."""
import numpy as np
import torch

from vlmrl.flexpi.libero_sim import _rdp, waypoints
from vlmrl.flexpi.steer import (ActionCodec, Steer, _guide, displacement, project_env, sample_chunks, segment_error,
                                steps_for, straight_env)

D, H = 32, 16
CH = [0, 1, 2, 3, 4, 5, 18]
CODEC = ActionCodec(mean=np.array([0.05, 0.06, -0.14, 0, 0.01, 0.05, 0.7]), std=np.array([0.3, 0.35, 0.4, 0.05, 0.07, 0.11, 0.46]),
                    channels=CH)


def _toy(c: torch.Tensor, alpha: float = 1.0):
    """A velocity field whose clean estimate is ``alpha * c + (1 - alpha) * x``; with alpha = 1 its flow ends at ``c``
    from any noise."""
    return lambda x, s: alpha * (x.float() - c) / max(s, 1e-6)


def _policy_chunk(B=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.zeros(B, H, 7)
    a[..., :3] = 0.3 * torch.randn(B, H, 3, generator=g)
    a[..., 3:6] = 0.05 * torch.randn(B, H, 3, generator=g)
    a[..., 6] = -1.0
    return CODEC.from_env(a, like=torch.zeros(B, H, D))


def test_codec_roundtrip_and_gripper_convention():
    a = torch.tensor([[[0.1, -0.2, 0.3, 0.01, 0.0, -0.02, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]]])
    z = CODEC.from_env(a, like=torch.zeros(1, 2, D))
    assert torch.allclose(CODEC.to_env(z), a, atol=1e-5)
    raw_grip = z[..., 18] * CODEC.std[6] + CODEC.mean[6]           # the model's raw gripper: 1 open, 0 close
    assert torch.allclose(raw_grip, torch.tensor([[0.0, 1.0]]), atol=1e-5)
    assert torch.all(z[..., 6:18] == 0)                            # padding untouched


def test_project_hits_the_displacement_and_respects_limits():
    a = CODEC.to_env(_policy_chunk())
    disp = np.array([[0.05, -0.03, 0.02], [0.0, 0.12, 0.0]])        # the second needs near-saturated steps
    n = np.array([8, 14])
    p = project_env(a, disp, n, grip=np.array([1.0, -1.0]))
    got = displacement(p, n).numpy()
    assert np.allclose(got[0], disp[0], atol=1e-4)
    assert p[..., :3].abs().max() <= 1.0 + 1e-6
    assert np.allclose(got[1], disp[1], atol=1e-4)
    assert np.allclose(project_env(a, [[0, 0.5, 0], [0, 0, 0]], [16, 4])[0, :, 1], 1.0)   # infeasible: saturates
    assert torch.all(p[0, :, 6] == 1.0) and torch.all(p[1, :, 6] == -1.0)
    assert torch.allclose(p[:, :, 3:6], a[:, :, 3:6])               # rotations stay the model's
    assert torch.allclose(p[0, 8:, :3], a[0, 8:, :3])               # steps after n untouched


def test_project_paces_the_move_per_segment():
    a = CODEC.to_env(_policy_chunk())
    disp, n = np.array([[0.08, 0.0, -0.04], [0.0, 0.05, 0.0]]), np.array([16, 12])
    p = project_env(a, disp, n, seg=8)
    assert np.allclose(displacement(p, [8, 8]).numpy(), disp * np.array([[0.5], [8 / 12]]), atol=1e-4)
    assert np.allclose(displacement(p, n).numpy(), disp, atol=1e-4)
    assert segment_error(p, disp, n, seg=8).abs().max() < 1e-4


def test_sampler_methods_on_a_toy_model():
    c = _policy_chunk()
    noise = torch.randn(c.shape, generator=torch.Generator().manual_seed(1))
    sig = [1.0, 0.75, 0.5, 0.25, 0.0]
    pol = sample_chunks(_toy(c), CODEC, noise, sig)
    assert torch.allclose(pol, c, atol=1e-4)                        # no steering: the model's chunk
    disp, n = np.array([[0.06, 0.0, -0.02], [-0.04, 0.05, 0.03]]), np.array([10, 12])
    base = np.linalg.norm(displacement(CODEC.to_env(c), n).numpy() - disp, axis=1)
    for method, tol in (("project", 1e-3), ("sdedit_project", 1e-3), ("guide", 0.1 * base.min())):
        out = CODEC.to_env(sample_chunks(_toy(c, 0.5), CODEC, noise, sig, Steer(disp, n, np.array([-1.0, 1.0]), method)))
        err = np.linalg.norm(displacement(out, n).numpy() - disp, axis=1)
        assert np.all(err < tol), (method, err)                     # projected exactly / guided close
        assert torch.all(out[1, :, 6] == 1.0)
    half = lambda st: np.linalg.norm(displacement(CODEC.to_env(sample_chunks(_toy(c, 0.5), CODEC, noise, sig, st)), n)
                                     .numpy() - disp, axis=1)
    assert np.all(half(Steer(disp, n, None, "sdedit", strength=0.5)) < half(None))   # starts from the straight line
    toy = _toy(c, alpha=0.5)                                        # the estimate depends on x: gradients flow
    x1 = _guide(toy, CODEC, noise, 0.75, Steer(disp, n, None, "guide", guide_iters=3))
    err = lambda x: np.linalg.norm(displacement(CODEC.to_env(x - 0.75 * toy(x, 0.75)), n).numpy() - disp)
    assert err(x1) < 0.5 * err(noise)


def test_trust_keeps_the_models_endpoint_within_the_radius():
    from vlmrl.flexpi.steer import trust_target
    a = CODEC.to_env(_policy_chunk())
    n = np.array([10, 10])
    own = displacement(a, n).numpy()
    cmd = own + np.array([[0.01, 0, 0], [0.0, 0.10, 0.0]])          # 1 cm off (inside 3 cm), 10 cm off (outside)
    t = trust_target(a, Steer(cmd, n, None, "trust", radius=0.03))
    assert np.allclose(t[0], own[0]) and np.isclose(np.linalg.norm(t[1] - cmd[1]), 0.03)
    c = _policy_chunk()
    out = CODEC.to_env(sample_chunks(_toy(c), CODEC, torch.zeros_like(c), [1.0, 0.5, 0.0], Steer(cmd, n, None, "trust")))
    err = np.linalg.norm(displacement(out, n).numpy() - cmd, axis=1)
    assert err[0] < 0.011 and abs(err[1] - 0.03) < 1e-3


def test_straight_and_steps():
    a = straight_env([[0.1, 0.0, -0.05]], [20], 32, grip=[1.0])
    assert np.allclose(displacement(torch.as_tensor(a), [20]).numpy(), [[0.1, 0.0, -0.05]], atol=1e-5)
    assert np.all(a[0, 20:, :3] == 0) and np.all(a[..., 6] == 1.0) and np.all(a[..., 3:6] == 0)
    assert list(steps_for([0.0, 0.03, 0.5])) == [4, 5, 32]


def test_waypoints_from_a_demo_path():
    t = np.linspace(0, 1, 50)[:, None]
    ee = np.r_[np.c_[t * 0.2, 0 * t, 1 - 0 * t], np.c_[0.2 + 0 * t, t * 0.1, 1 - 0.1 * t]]   # an L-shaped path
    grip = np.r_[-np.ones(50), np.ones(50)]
    wps = waypoints(ee, grip, tol=0.01)
    assert [g for _, g in wps] == [-1.0, 1.0, 1.0]
    assert np.allclose(wps[0][0], ee[49]) and np.allclose(wps[1][0], ee[50]) and np.allclose(wps[-1][0], ee[-1])
    assert _rdp(ee[:50], 0.01) == [0, 49]
    assert [i for *_, i in waypoints(ee, grip, tol=0.01, index=True)] == [49, 50, 99]


def test_expert_step_targets_the_next_waypoint_within_reach():
    from vlmrl.flexpi.libero_sim import expert_step
    t = np.linspace(0, 1, 50)[:, None]
    ee = np.r_[np.c_[t * 0.2, 0 * t, 1 - 0 * t], np.c_[0.2 + 0 * t, t * 0.1, 1 - 0.1 * t]]
    grip = np.r_[-np.ones(50), np.ones(50)]
    d, g, i = expert_step(ee, grip, 40, max_move=0.15, tol=0.01)       # 2 cm to the corner: the waypoint itself
    assert i == 49 and g == -1.0 and np.allclose(d, ee[49] - ee[40])
    d, g, i = expert_step(ee, grip, 0, max_move=0.15, tol=0.01)        # the corner is 20 cm away: 15 cm along the path
    assert 0.15 < np.linalg.norm(d) < 0.16 and i < 49 and g == -1.0
    d, g, i = expert_step(ee, grip, 49, max_move=0.15, tol=0.01)       # at the corner: the grip flips
    assert i == 50 and g == 1.0


class _ArmEnv:
    """A point hand that moves GAIN metres per step per unit of xyz action (LIBERO's controller, idealized)."""

    def __init__(self, p=(0.0, 0.0, 1.0)):
        self.p = np.array(p, float)

    def obs(self):
        return {"robot0_eef_pos": self.p.copy()}

    def step(self, a):
        from vlmrl.flexpi.steer import GAIN
        self.p = self.p + np.asarray(a[:3]) * GAIN
        return self.obs(), 0.0, False, {}


class _FakeFlexPi:
    """Chunks from the toy sampler (the model's own chunk drifts along +y) through the real steering code."""
    horizon = 16

    def __init__(self):
        self.batches = []

    def prompt(self, text):
        return text

    def inputs_from_libero(self, obs, env):
        return obs

    def chunks(self, inputs, prompts, steer=None):
        self.batches.append(len(inputs))
        B = len(inputs)
        a = torch.zeros(B, self.horizon, 7)
        a[..., 1] = 0.5
        a[..., 6] = -1.0
        c = CODEC.from_env(a, like=torch.zeros(B, self.horizon, D))
        z = sample_chunks(_toy(c, 0.5), CODEC, torch.zeros_like(c), [1.0, 0.75, 0.5, 0.25, 0.0], steer)
        return CODEC.to_env(z).numpy()


def test_mover_reaches_targets_and_batches_requests():
    from vlmrl.flexpi.libero_sim import Mover, drive
    fp = _FakeFlexPi()
    envs = [_ArmEnv(), _ArmEnv((0.1, 0.0, 1.0))]
    movers = {k: Mover(e, "task", "project", fp, replan=8, max_steps=64) for k, e in enumerate(envs)}
    targets = {0: np.array([0.08, -0.05, 1.03]), 1: np.array([0.0, 0.06, 0.95])}
    out = drive(movers, {k: movers[k].move_gen(envs[k].obs(), targets[k], +1.0) for k in movers})
    for k, r in out.items():
        assert r.reached and r.error < 0.01, (k, r.error)
        assert movers[k].grip == 1.0                                 # closed after the move
    assert max(fp.batches) == 2                                      # both movers' requests in one call
    straight = Mover(_ArmEnv(), "task", "straight")
    r = straight.move(straight.env.obs(), [0.05, 0.05, 1.0])
    assert r.reached and r.steps < 20


def test_retarget_follows_object_then_target():
    from vlmrl.flexpi.libero_sim import retarget
    moves = [(np.zeros(3), -1.0), (np.ones(3), 1.0), (2 * np.ones(3), 1.0), (3 * np.ones(3), -1.0), (4 * np.ones(3), -1.0)]
    demo = [(np.zeros(3), np.ones(3))]
    now = [(np.array([0.1, 0, 0]), np.array([1.0, 1.2, 1.0]))]          # object moved +x 0.1, target +y 0.2
    out = [p for p, _ in retarget(moves, demo, now)]
    assert np.allclose(out[0], [0.1, 0, 0]) and np.allclose(out[1], [1.1, 1, 1])          # reach and grasp: object
    assert np.allclose(out[2], [2, 2.2, 2]) and np.allclose(out[3], [3, 3.2, 3]) and np.allclose(out[4], [4, 4.2, 4])


def test_action_conditioning_mask():
    from vlmrl.flexpi.runtime import enable_action_conditioning

    from types import SimpleNamespace as NS

    class Video(torch.nn.Module):
        hidden_dim = 8

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Linear(2, 2)

    class M:
        video_expert, action_expert = Video(), NS(action_dim=4)

        def _build_mot_attention_mask_unified(self, Sv, Sa, Sd, Sp, tpf, dtpf, ptpf, device):
            return torch.zeros(Sv + Sd + Sp + Sa, Sv + Sd + Sp + Sa, dtype=torch.bool)

        def _predict_joint_noise_unified_impl(self, gt_action=None):
            return self.video_expert.action_conditioned, gt_action

    m = enable_action_conditioning(M())
    Sv, Sa, Sd, Sp, tpf, dtpf, ptpf = 6, 2, 4, 6, 2, 2, 2
    assert not m._build_mot_attention_mask_unified(Sv, Sa, Sd, Sp, tpf, dtpf, ptpf, "cpu").any()
    a = torch.ones(1, 4, 4)
    assert m._predict_joint_noise_unified_impl(gt_action=a) == (False, None)      # off: the actions are dropped
    m.act_cond = True
    mask = m._build_mot_attention_mask_unified(Sv, Sa, Sd, Sp, tpf, dtpf, ptpf, "cpu")
    a0 = Sv + Sd + Sp
    rows = mask[:, a0:].any(1)
    assert rows[tpf:Sv].all() and rows[Sv + dtpf:Sv + Sd].all() and rows[Sv + Sd + ptpf:a0].all()
    assert not rows[:tpf].any() and not rows[Sv:Sv + dtpf].any() and not rows[a0:].any()   # first frames, actions
    on, given = m._predict_joint_noise_unified_impl(gt_action=a)                    # Wan's action cross-attention
    assert on and given is a and not m.video_expert.action_conditioned
    assert m.video_expert.action_embedding(a).shape == (1, 4, 8)


def test_server_helpers():
    from vlmrl.flexpi.server import VLM_TO_WORLD, budget, readable
    assert readable("akita_black_bowl_1") == "akita black bowl" and readable("basket_1_contain_region") == "basket"
    assert readable("plate_1") == "plate" and budget("libero_10_swap") == 700 and budget("libero_spatial_lan") == 400
    assert np.allclose(VLM_TO_WORLD @ [1, 0, 0], [0, 1, 0])          # +dx (right in the image) is world +y
    assert np.allclose(VLM_TO_WORLD @ [0, 1, 0], [-1, 0, 0])         # +dy (away from the camera) is world -x


def test_instructions_of_perturbed_suites():
    from vlmrl.flexpi.libero_sim import instruction
    base = "pick up the black bowl from table center and place it on the plate"
    for suffix in (" table 12", " tb 3", " light 7", " add 10", " level2 sample4", " view 0 0 100 0 0 initstate 3",
                   " view -15 0 100 0 0 initstate 0 noise 22"):
        assert instruction("libero_spatial", base + suffix, "x") == base
    assert instruction("libero_spatial", base, "x") == base
    assert instruction("libero_spatial_lan", base, "lift the bowl and set it on the plate") == \
        "lift the bowl and set it on the plate"


def test_snapshot_restores_the_grippers_accumulated_command():
    from types import SimpleNamespace as NS

    from vlmrl.flexpi.libero_sim import restore, snapshot

    class Gripper:                          # robosuite's Panda gripper: the command accumulates 0.01 per call
        speed = 0.01

        def __init__(self):
            self.current_action = np.zeros(2)

        def format_action(self, a):
            self.current_action = np.clip(self.current_action + np.array([-1.0, 1.0]) * self.speed * np.sign(a), -1, 1)
            return self.current_action

    class Env:
        def __init__(self):
            self.env = NS(robots=[NS(gripper=Gripper())], timestep=5, done=True)
            self.sim = np.zeros(3)

        def get_sim_state(self):
            return self.sim.copy()

        def set_init_state(self, st):
            self.sim = np.array(st)
            return {"sim": self.sim}

    env = Env()
    g = env.env.robots[0].gripper
    g.current_action = np.array([-1.0, 1.0])                 # holding: closed
    held = snapshot(env)
    g.current_action = np.array([1.0, -1.0])                 # another branch opened the fingers
    restore(env, held)
    assert np.allclose(g.current_action, [-1.0, 1.0]) and env.env.timestep == 0 and not env.env.done
    restore(env, np.ones(3), grip=-1.0)                      # a bare demonstration state, last commanded open
    assert np.allclose(g.current_action, [1.0, -1.0]) and np.allclose(env.sim, 1.0)


def test_server_keeps_each_tasks_slots_on_one_worker():
    """A batch of tasks x demonstrations never puts more tasks on a worker than it keeps envs (no env swaps, whose
    rebuilt envs do not reproduce the restored state), and the load stays balanced."""
    import collections

    from vlmrl.flexpi.server import LiberoServer

    class S:
        _assign = LiberoServer._assign

    for cap, n_tasks, per in [(2, 14, 4), (2, 16, 4), (6, 48, 2)]:
        s = S()
        s.cfg = {"envs_per_worker": cap}
        keys = [("suite", t) for t in range(n_tasks) for _ in range(per)] if cap == 2 else \
            [("suite", t) for _ in range(per) for t in range(n_tasks)]          # the eval sampler's order: tasks in turn
        live, tasks = collections.Counter(), collections.defaultdict(set)
        ws = s._assign(keys, live, tasks, list(range(8)))
        assert len(ws) == len(keys) and max(len(v) for v in tasks.values()) <= cap
        assert max(live.values()) - min(live.values()) <= per
