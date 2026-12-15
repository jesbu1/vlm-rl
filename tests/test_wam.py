"""The world-action model (vlmrl/wam): model shapes, the episode format, tiny CPU training runs, the WorldActionModel
adapter (with WorldModelVecEnv and the Metaworld text interface) and the evaluations. Metaworld-dependent tests are
skipped without metaworld."""
import dataclasses

import numpy as np
import pytest
import torch

from vlmrl.envs.base import VecEnv
from vlmrl.envs.world_model import WorldModelVecEnv
from vlmrl.types import Obs, StepResult, Trajectory, Turn
from vlmrl.wam import data as D
from vlmrl.wam.adapter import MetaWorldWAM, wam_obs
from vlmrl.wam.model import VAE, VAEConfig, WAMConfig, WAMDiT, alpha_bars, sample
from vlmrl.wam.train import VAETrainConfig, WAMTrainConfig, finetune, train_vae, train_wam

IMG = 32
TINY_VAE = VAEConfig(image_size=IMG, latent_channels=4, depth=2, width=8, res_blocks=0)
TINY_WAM = WAMConfig(d_model=32, heads=2, depth=2, num_timesteps=50)


def _obs(rng, hand, grip=1.0, obj=(5.0, 0.0, -10.0), t=0):
    img = rng.integers(0, 255, (IMG, IMG, 3), dtype=np.uint8)
    return Obs(image=img, state=np.r_[hand, grip].astype(np.float32),
               extras={"object_offset": list(obj), "goal_offset": [10.0, 2.0, 0.0], "moved": [0.0, 0.0, 0.0],
                       "path": 10 * t, "mw_progress": 1.0})


def _episodes(n=6, T=4, names=("reach-v3", "push-v3"), seed=0):
    rng = np.random.default_rng(seed)
    eps = []
    for i in range(n):
        name = names[i % len(names)]
        ep = D.Episode(env_name=name, meta={"benchmark": f"ML1:{name}", "split": "train", "task": i, "seed": 0,
                                            "bench_seed": 1000, "noise": 0.5, "random_p": 0.0 if i % 3 else 0.3,
                                            "rand_vec": rng.normal(size=6), "end": "max_turns"})
        hand = np.array([0.0, 60.0, 15.0])
        ep.add_obs(_obs(rng, hand), expert_action=[1.0, 0.0, -1.0, 1.0])
        for t in range(T):
            a = np.array([1.0, 0.5, -1.0, -1.0 if t >= 2 else 1.0], np.float32)
            ep.add_action(a, random=bool(t % 2 and i % 3 == 0))
            hand = hand + a[:3]
            ep.add_obs(_obs(rng, hand, grip=0.4 if t >= 2 else 1.0, t=t + 1), expert_action=a, success=t == T - 1 and i % 2 == 0)
        eps.append(ep)
    return eps


@pytest.fixture(scope="module")
def shards(tmp_path_factory):
    d = tmp_path_factory.mktemp("wam")
    p1 = D.save_episodes(str(d / "a.npz"), _episodes(6, seed=0), np.eye(3))
    p2 = D.save_episodes(str(d / "b.npz"), _episodes(4, seed=1), np.eye(3))
    return d, [p1, p2]


@pytest.fixture(scope="module")
def ckpt(shards):
    d, paths = shards
    vae = train_vae(VAETrainConfig(data=paths, out=str(d / "vae.pt"), vae=TINY_VAE, steps=3, batch=4, max_frames=40,
                                   val_frames=8, log_every=2, device="cpu"))
    out = train_wam(WAMTrainConfig(data=paths, vae=vae, out=str(d / "wam"), model=TINY_WAM, steps=4, batch=8,
                                   eval_every=2, sample_steps=3, text_model=None, val_frac=0.2, device="cpu"))
    return out


def test_model_shapes_and_sampling():
    cfg = dataclasses.replace(TINY_WAM, latent_channels=4, latent_size=8)
    m = WAMDiT(cfg)
    B = 3
    z, a, s = torch.randn(B, 4, 8, 8), torch.randn(B, 4), torch.randn(B, 7)
    t = torch.randint(50, (B,))
    hist, past, st, text = torch.randn(B, 2, 4, 8, 8), torch.randn(B, 1, 4), torch.randn(B, 7), torch.randn(B, 384)
    vz, va, vs, logit = m(z, a, s, t, t, text, hist, past, st)
    assert vz.shape == z.shape and va.shape == a.shape and vs.shape == s.shape and logit.shape == (B,)
    ab = alpha_bars(cfg)
    z1, s1, l1, none = sample(m, ab, 3, "world", text, hist, past, st, action=a)
    assert z1.shape == (B, 4, 8, 8) and s1.shape == (B, 7) and l1.shape == (B,) and none is None
    *_, act = sample(m, ab, 3, "policy", text, hist, past, st)
    assert act.shape == (B, 4)
    vae = VAE(TINY_VAE)
    x = torch.rand(2, 3, IMG, IMG)
    rec, mu, lv = vae(x)
    assert rec.shape == x.shape and mu.shape == (2, 4, 8, 8)


def test_episode_format_roundtrip(shards):
    _, paths = shards
    data = D.load_episodes(paths)
    assert data.n_episodes == 10 and len(data) == 10 * 5
    assert list(data.ep_len) == [5] * 10 and data.ep_first[1] == 5
    s = data.steps
    assert s["image"].shape == (50, IMG, IMG, 3) and s["image"].dtype == np.uint8
    assert np.isnan(s["action"][4]).all() and np.isfinite(s["action"][:4]).all()   # no move from the last observation
    assert s["success"][4] and not s["success"][9] and s["episode"][-1] == 9          # episode ids made global
    assert data.select(["reach"]).n_episodes == 5 and set(data.select(["push-v3"]).eps["env_name"]) == {"push-v3"}
    st = data.start_states()
    assert len(st) == 10 and st[0]["env_name"] == "reach-v3" and st[0]["image"].shape == (IMG, IMG, 3)
    assert st[0]["instruction"] and st[0]["goal_offset"] is not None and st[0]["benchmark"] == "ML1:reach-v3"
    assert np.allclose(st[0]["expert_action"], [1, 0, -1, 1])
    noimg = D.load_episodes(paths, images=False)
    assert "image" not in noimg.steps and "image" not in noimg.start_states([0])[0]


def test_episode_from_trajectory(tmp_path):
    rng = np.random.default_rng(0)
    o0, o1 = _obs(rng, np.zeros(3)), _obs(rng, np.ones(3), t=1)
    tr = Trajectory(group_id=0, start_state={"env_name": "reach-v3", "benchmark": "ML10", "split": "train", "task": 2, "seed": 5})
    tr.turns = [Turn(obs=o0, response="", action=np.array([1.0, 1, 1, 0]), result=StepResult(obs=o1, info={"success": True}))]
    tr.end_reason = "success"
    ep = D.episode_from_trajectory(tr)
    data = D.load_episodes(D.save_episodes(str(tmp_path / "t.npz"), [ep]))
    assert len(data) == 2 and data.steps["success"][1] and np.isnan(data.steps["expert_action"]).all()
    assert data.eps["benchmark"][0] == "ML10" and data.eps["task"][0] == 2


def test_clip_move():
    a = D.clip_move(np.array([30.0, 40.0, 0.0, -1.0]))
    assert np.allclose(a, [6.0, 8.0, 0.0, -1.0])


def test_tiny_training_and_checkpoint(ckpt, shards):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert ck["step"] == 4 and set(ck["tasks"]) == {"reach-v3", "push-v3"}
    assert ck["model_cfg"]["latent_size"] == 8 and ck["model_cfg"]["state_dim"] == 7
    assert len(ck["text_table"]) >= 40 and "vae_state" in ck
    d, paths = shards
    assert any(str(p).endswith(".npy") for p in d.iterdir())          # latent caches written next to the shards
    only = train_vae(VAETrainConfig(data=paths, tasks=["push"], out=str(d / "vae_push.pt"), vae=TINY_VAE, steps=1,
                                    batch=2, max_frames=10, val_frames=2, device="cpu"))
    assert torch.load(only, weights_only=False)["config"]["latent_channels"] == 4
    with pytest.raises(AssertionError):
        train_vae(VAETrainConfig(data=paths, tasks=["sweep"], out=str(d / "v.pt"), vae=TINY_VAE, steps=1, device="cpu"))


def test_adapter_protocol_and_policy(ckpt, shards):
    _, paths = shards
    data = D.load_episodes(paths)
    wam = MetaWorldWAM(ckpt, device="cpu", sample_steps=2, policy_steps=2)
    starts = data.start_states([0, 5, 12])
    states = wam.init(starts)
    assert len(states) == 3 and wam.render(states)[0] is starts[0]["image"] or np.array_equal(wam.render(states)[0], starts[0]["image"])
    a = wam.predict_action(states)
    assert a.shape == (3, 4) and set(np.unique(a[:, 3])) <= {-1.0, 1.0} and (np.linalg.norm(a[:, :3], axis=1) <= 10 + 1e-4).all()
    nxt, frames, ex = wam.step(states, np.array([[30.0, 0, 0, -1], [0, 0, 1, 0], [1, 1, 1, 1]]))
    assert len(nxt) == 3 and frames[0].shape == (IMG, IMG, 3) and frames[0].dtype == np.uint8
    p = ex["success_prob"]
    assert p.shape == (3,) and ((0 <= p) & (p <= 1)).all() and ex["success"].dtype == bool
    assert np.array_equal(ex["success"], p >= 0.5) and np.array_equal(ex["done"], p)
    assert ex["state"].shape == (3, 4) and ex["object_offset"].shape == (3, 3) and ex["moved"].shape == (3, 3)
    assert np.allclose(nxt[0]["past"][-1], [10.0, 0, 0, -1])            # the executed (clipped) move is the history
    assert nxt[0]["t"] == 1 and torch.equal(nxt[0]["z"][0], states[0]["z"][1])
    # goal offset dead-reckoned from the start offset and the hand's predicted motion
    g0 = np.asarray(starts[0]["goal_offset"]) - (ex["moved"][0])
    assert np.allclose(ex["goal_offset"][0], g0, atol=1e-4)
    # a real observation advances the state the same way
    obs = wam.observe(states, a, [Obs(image=data.steps["image"][1], state=data.steps["state"][1],
                                      extras={"object_offset": data.steps["object_offset"][1]})] * 3)
    assert obs[0]["t"] == 1 and np.allclose(obs[0]["state"][:4], data.steps["state"][1])


def test_adapter_in_world_model_vec_env_with_metaworld_interface(ckpt, shards, rng):
    from vlmrl.envs.metaworld import MetaWorldTextInterface
    from vlmrl.rollout import rollout
    _, paths = shards
    data = D.load_episodes(paths)
    env = WorldModelVecEnv(MetaWorldWAM(ckpt, device="cpu", sample_steps=2), obs_fn=wam_obs)
    assert isinstance(env, VecEnv)
    itf = MetaWorldTextInterface(prompt_style="compact_rel", action_frame="camera", object_text=True, goal_text=True)
    starts = data.start_states([0, 5])
    obs = env.reset(starts)
    msg = itf.observation_message(obs[0], 0, None, False)
    assert "Object: dx=" in msg[-1]["text"] and "Goal: dx=" in msg[-1]["text"]
    reply = lambda batch: ['{"dx": 3.0, "dy": -1.0, "dz": 0.5, "grip": "close"}'] * len(batch)
    trajs = rollout(reply, env, itf, starts, [0, 0], max_turns=3)
    assert all(1 <= len(t.turns) <= 3 and t.num_invalid == 0 for t in trajs)
    r = trajs[0].turns[0].result
    assert r.obs.image.shape == (IMG, IMG, 3) and "moved" in r.obs.extras and "success" in r.info
    assert r.info["success"] == (r.info["success_prob"] >= 0.5) and r.terminated == (r.info["done"] >= 0.5)


def test_finetune_continues_from_checkpoint(ckpt, shards, tmp_path):
    _, paths = shards
    out = finetune(ckpt, [paths[1]], str(tmp_path / "ft"), steps=2, eval_every=1, sample_steps=2, device="cpu")
    a, b = (torch.load(p, map_location="cpu", weights_only=False) for p in (ckpt, out))
    assert b["step"] == 2 and b["stats"]["latent_mean"] == a["stats"]["latent_mean"]     # normalization kept
    assert b["train_cfg"]["init"] == ckpt


def test_frame_prediction_and_strips(ckpt, shards, tmp_path):
    from vlmrl.wam.eval import frame_prediction, save_strips
    _, paths = shards
    data = D.load_episodes(paths)
    wam = MetaWorldWAM(ckpt, device="cpu", sample_steps=2)
    res = frame_prediction(wam, data, horizons=(1, 3), max_windows=12)
    assert res["h1"]["n"] > 0 and 0 < res["h1"]["mse"] < 1 and res["h1"]["psnr"] > 0 and "vae_psnr" in res["h3"]
    assert 0 <= res["success_head"]["accuracy"] <= 1
    png = save_strips(wam, data, [0, 1], str(tmp_path / "s.png"))
    from PIL import Image
    assert Image.open(png).size[0] == IMG * 10


# ----------------------------------------------------------------------------- with metaworld

def test_collect_episodes_and_closed_loop_with_metaworld(ckpt, tmp_path):
    pytest.importorskip("metaworld")
    from vlmrl.wam.eval import closed_loop
    starts = D.variation_pool("reach-v3", [1000])[:2]
    try:
        eps, frame = D.collect_episodes("ML1:reach-v3", starts, np.random.default_rng(0), max_turns=2, image_size=IMG)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no headless MuJoCo renderer: {e}")
    assert len(eps) == 2 and frame.shape == (3, 3)
    data = D.load_episodes(D.save_episodes(str(tmp_path / "mw.npz"), eps, frame))
    assert np.isfinite(data.steps["expert_action"]).all() and data.steps["image"].shape[1:] == (IMG, IMG, 3)
    assert np.isfinite(data.steps["object_offset"]).all() and data.eps["bench_seed"][0] == 1000
    wam = MetaWorldWAM(ckpt, device="cpu", sample_steps=2, policy_steps=2)
    res = closed_loop(wam, "ML10", "train", ["reach-v3"], episodes_per_task=1, max_turns=2, image_size=IMG)
    assert set(res["tasks"]) == {"reach-v3"} and 0 <= res["mean"] <= 1


def test_checkpoint_in_metaworld_wam_env_offline_with_action_align(ckpt, shards, rng):
    """The RL side (env=metaworld_wam): offline starts from ``offline_records``, the WAM from ``make_wam``, observations
    with the fields the Metaworld prompt reads, ``ref_action`` from the WAM's action head, the action_align reward."""
    from vlmrl.envs.metaworld import MetaWorldConfig
    from vlmrl.envs.metaworld_wam import make_metaworld_wam
    from vlmrl.rewards import build_reward
    from vlmrl.rollout import rollout
    from vlmrl.wam.adapter import make_wam
    _, paths = shards
    recs = D.offline_records(paths)
    assert len(recs) == 10 * 4 and all(r["split"] == "train" and "sim" in r and "ref_action" in r for r in recs)
    assert len(D.offline_records(paths, rows="first", tasks=["push"])) == 5      # 3 + 2 push episodes
    kw = dict(benchmark="ML10", prompt_style="compact_rel", action_frame="camera", object_text=True, goal_text=True,
              image_size=IMG, max_turns=3)
    b = make_metaworld_wam(wam="vlmrl.wam.adapter:make_wam", wam_kwargs={"checkpoint": ckpt, "device": "cpu",
                                                                       "sample_steps": 2, "policy_steps": 2},
                           start="offline", dataset_loader="vlmrl.wam.data:offline_records",
                           dataset_kwargs={"paths": paths}, **kw)
    env = b.make_vec_env()
    starts = b.train_sampler.sample(4, rng)
    reply = lambda batch: ['{"dx": 3.0, "dy": -1.0, "dz": 0.5, "grip": "close"}'] * len(batch)
    trajs = rollout(reply, env, b.interface, starts, [0, 0, 1, 1], b.max_turns)
    o0, o1 = trajs[0].turns[0].obs, trajs[0].turns[0].result.obs
    assert o0.extras["object_offset"] is not None and np.asarray(o0.extras["ref_action"]).shape == (4,)
    assert {"moved", "object_offset", "ref_action"} <= set(o1.extras) and o1.state.shape == (4,)
    assert "Object: dx=" in b.interface.observation_message(o0, 0, None, False)[-1]["text"]
    scores = build_reward("action_align")([trajs])[0]
    assert len(scores) == 4 and all(0.0 <= x <= 1.0 for x in scores)
    with pytest.raises(AssertionError):           # a config in another action frame is rejected
        make_wam(cfg=MetaWorldConfig(action_frame="world", image_size=IMG), checkpoint=ckpt, device="cpu")


def test_probe_judge_pairs_episodes_and_rules(ckpt, tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("probe_judge", "scripts/probe_judge.py")
    pj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pj)
    data = D.load_episodes(D.save_episodes(str(tmp_path / "push.npz"), _episodes(6, names=("push-v3",)), np.eye(3)))
    pairs = pj.episode_pairs(data, 6, "success", np.random.default_rng(0))
    ep = data.steps["episode"]
    succ = {e: bool(data.steps["success"][ep == e].any()) for e in range(data.n_episodes)}
    assert pairs and all(succ[a] and not succ[b] and t == str(data.eps["env_name"][a]) for a, b, t in pairs)
    assert pj.episode_pairs(data, 6, "progress", np.random.default_rng(0)) == []    # equal distances: no pairs
    eps = [e for a, b, _ in pairs for e in (a, b)]
    real, imagined = pj.real_episodes(data, eps), pj.wam_episodes(data, eps, ckpt, sample_steps=2)
    for e in eps:
        assert len(real[e]["frames"]) == len(imagined[e]["frames"]) == int((ep == e).sum())
    t = pj.traj(real[eps[0]], "push-v3")
    assert len(t.turns) == len(real[eps[0]]["frames"]) - 1 and t.turns[-1].result.obs.extras["object_offset"] is not None
    r = pj.rank(pj.state_rules()["success_head"], pairs, real)
    assert r["accuracy"] == 1.0 and r["tie_rate"] == 0.0
    op, oe = pj.onestep_episodes(data, 4, ckpt, 2, np.random.default_rng(0))      # one imagined move each
    assert len(op) == 4 and all(a[0] == "expert" and b[0] == "random" and a[1] == b[1] for a, b, _ in op)
    assert all(len(oe[k]["frames"]) == 2 for k in oe)
    assert 0 <= pj.rank(pj.state_rules()["pref_wam_obj"], op, oe)["accuracy"] <= 1


def test_wam_control_inverse_dynamics_and_projection(ckpt, shards):
    from vlmrl.wam.adapter import MetaWorldWAM
    from vlmrl.wam.control import inverse_dynamics, project
    _, paths = shards
    data = D.load_episodes(paths)
    wam = MetaWorldWAM(ckpt, device="cpu", sample_steps=2, policy_steps=2)
    states = wam.init(data.start_states(data.ep_first[:3]))
    hand = np.stack([s["state"][:3] for s in states])
    moves, pred, straight = inverse_dynamics(wam, states, hand + np.array([3.0, 0.0, 0.0]), iters=3, steps=2)
    assert moves.shape == (3, 4) and pred.shape == (3, 3) and np.isfinite(moves).all()
    assert np.allclose(np.linalg.norm(straight[:, :3], axis=1), 3.0, atol=1e-4)      # R = I in the fixture
    cmd = np.array([[2.0, 0.0, 0.0, 1.0]] * 3, np.float32)
    assert np.allclose(project(wam, states, cmd, 0.0)[:, :3], cmd[:, :3])
    for mode, uncond in (("sdedit", False), ("invert", False), ("sdedit", True)):
        out = project(wam, states, cmd, 0.5, mode, steps=4, unconditional=uncond)
        assert out.shape == (3, 4) and set(np.unique(out[:, 3])) <= {-1.0, 1.0}
        assert (np.linalg.norm(out[:, :3], axis=1) <= 10.0 + 1e-4).all()


def test_target_conditioned_wam_trains_and_steers(shards, tmp_path):
    import dataclasses
    d, paths = shards
    vae = train_vae(VAETrainConfig(data=paths, out=str(tmp_path / "vae.pt"), vae=TINY_VAE, steps=2, batch=4,
                                   max_frames=40, val_frames=8, log_every=2, device="cpu"))
    out = train_wam(WAMTrainConfig(data=paths, vae=vae, out=str(tmp_path / "wam"), steps=3, batch=8, eval_every=3,
                                   sample_steps=2, text_model=None, val_frac=0.2, device="cpu", p_world=0.4,
                                   p_policy=0.3, p_goal=0.3, model=dataclasses.replace(TINY_WAM, target_dim=5)))
    from vlmrl.wam.adapter import MetaWorldWAM
    from vlmrl.wam.train import goal_target
    wam = MetaWorldWAM(out, device="cpu", sample_steps=2, policy_steps=2)
    data = D.load_episodes(paths)
    states = wam.init(data.start_states(data.ep_first[:3]))
    moves = wam.goal_action(states, [[5.0, 0.0, 0.0, -1.0]] * 3)
    assert moves.shape == (3, 4) and np.isfinite(moves).all() and set(np.unique(moves[:, 3])) <= {-1.0, 0.0, 1.0}
    assert np.allclose(goal_target([[10.0, 0, 0]], [-1.0]), [[1.0, 0, 0, -1.0, 1.0]])
    with pytest.raises(AssertionError):                              # a checkpoint without the target input
        MetaWorldWAM(str(tmp_path / "missing") if False else wam_ckpt_without_target(d), device="cpu").goal_action(states, [[1, 0, 0, 0]] * 3)


def wam_ckpt_without_target(d):
    return str(d / "wam" / "wam.pt")


def test_wam_update_finetunes_on_real_trajectories_and_restores(ckpt, shards, tmp_path):
    from types import SimpleNamespace as NS

    import torch

    from vlmrl.wam.adapter import MetaWorldWAM
    _, paths = shards
    data = D.load_episodes(paths)
    wam = MetaWorldWAM(ckpt, device="cpu", sample_steps=2, policy_steps=2)
    wam.refresh_steps = 2
    rng = np.random.default_rng(0)

    def traj(name):
        hand = np.array([0.0, 60.0, 15.0])
        turns = []
        obs = _obs(rng, hand)
        for t in range(3):
            a = np.array([1.0, 0.0, -1.0, 1.0], np.float32)
            hand = hand + a[:3]
            nxt = _obs(rng, hand, t=t + 1)
            turns.append(NS(obs=obs, action=a, result=NS(obs=nxt, info={"success": t == 2})))
            obs = nxt
        return NS(start_state={"env_name": name, "benchmark": f"ML1:{name}", "split": "train"}, turns=turns,
                  end_reason="success")
    before = {k: v.clone() for k, v in wam.model.state_dict().items()}
    m = wam.update([traj("push-v3"), traj("reach-v3")], str(tmp_path / "refresh"))
    assert m["refresh_episodes"] == 2 and m["refresh_buffer"] == 1
    after = wam.model.state_dict()
    assert any(not torch.equal(before[k], after[k]) for k in before)               # the weights moved
    fresh = MetaWorldWAM(ckpt, device="cpu")
    assert fresh.restore(str(tmp_path / "refresh")) and len(fresh._real) == 1
    assert all(torch.equal(fresh.model.state_dict()[k], after[k]) for k in after)
    assert not MetaWorldWAM(ckpt, device="cpu").restore(str(tmp_path / "nothing"))


def test_value_head_trains_and_reaches_the_step_extras(shards, tmp_path):
    import dataclasses
    d, paths = shards
    vae = train_vae(VAETrainConfig(data=paths, out=str(tmp_path / "vae.pt"), vae=TINY_VAE, steps=2, batch=4,
                                   max_frames=40, val_frames=8, log_every=2, device="cpu"))
    out = train_wam(WAMTrainConfig(data=paths, vae=vae, out=str(tmp_path / "wam"), steps=3, batch=8, eval_every=3,
                                   sample_steps=2, text_model=None, val_frac=0.2, device="cpu",
                                   model=dataclasses.replace(TINY_WAM, value_head=True)))
    from vlmrl.wam.adapter import MetaWorldWAM
    from vlmrl.wam.train import Transitions
    wam = MetaWorldWAM(out, device="cpu", sample_steps=2, policy_steps=2)
    data = D.load_episodes(paths)
    states = wam.init(data.start_states(data.ep_first[:3]))
    _, _, ex = wam.step(states, np.zeros((3, 4), np.float32))
    assert ex["value"].shape == (3,) and ((ex["value"] >= 0) & (ex["value"] <= 1)).all()
    assert 0 <= ex["success_prob"].min() and ex["success_prob"].max() <= 1
    # value targets: discounted moves to the first success, 0 in failed episodes
    import torch
    from vlmrl.wam.train import WAMTrainConfig as C, compute_stats
    data.steps["latent"] = np.zeros((len(data), 4, 7, 7), np.float32)
    cfg = C(value_gamma=0.5)
    tr = Transitions(data, dataclasses.replace(TINY_WAM, value_head=True, latent_channels=4, latent_size=7), cfg,
                     compute_stats(data, cfg), {k: np.zeros(8, np.float32) for k in __import__("vlmrl.envs.metaworld", fromlist=["TASK_TEXT"]).TASK_TEXT.values()}, "cpu")
    ep = data.steps["episode"][tr.rows]
    succ_ep = {e for e in set(ep.tolist()) if data.steps["success"][data.steps["episode"] == e].any()}
    v = tr.value.numpy()
    assert all(v[i] == 0 for i in range(len(v)) if ep[i] not in succ_ep)
    assert all(0 < v[i] <= 1 for i in range(len(v)) if ep[i] in succ_ep)
    assert torch.is_tensor(tr.value)


def test_play_policy_plans_make_valid_moves_toward_the_object():
    from types import SimpleNamespace as NS
    rng = np.random.default_rng(0)
    seen = set()
    for i in range(30):
        pol = D.PlayPolicy(np.random.default_rng(i))
        seen.add(pol.plan)
        obj = np.array([20.0, 5.0, -10.0])
        grips = []
        for t in range(12):
            a = pol.act(NS(extras={"object_offset": obj.tolist()}))
            assert a.shape == (4,) and np.isfinite(a).all() and np.linalg.norm(a[:3]) <= 10.0 + 1e-4
            obj = obj - a[:3] if pol.plan != "carry" or pol.phase < 4 else obj      # the hand moves toward it
            grips.append(a[3])
        if pol.plan == "carry":
            assert -1.0 in grips                                               # it closes on the object
    assert seen == {"carry", "push", "poke"}
    assert D.NoiseMix().p_play == 0.0


def test_libero_style_episodes_train_and_run_in_the_libero_wam_env(tmp_path, rng):
    """LIBERO-style shards (``suite:id`` tasks, recorded instructions): the instruction table, task selection, offline
    records with lazily read frames, and ``env=libero_wam`` (one imagined move) with the LIBERO text interface."""
    import json

    from vlmrl.envs.libero_wam import make_libero_wam
    eps = _episodes(6, names=("libero_spatial:0", "libero_object:3"), seed=2)
    for i, e in enumerate(eps):
        e.meta["instruction"] = f"put object {i % 2} somewhere"
    p = D.save_episodes(str(tmp_path / "l.npz"), eps, np.eye(3))
    data = D.load_episodes([p])
    assert data.instruction(0) == "put object 0 somewhere" and data.select(["libero_object:3"]).n_episodes == 3
    assert D.resolve_tasks("libero_spatial:0-2,libero_object:3") == ["libero_spatial:0", "libero_spatial:1",
                                                                     "libero_spatial:2", "libero_object:3"]
    recs = D.offline_records([p], tasks="libero_object:3", max_records=5, seed=0)
    full = D.offline_records([p], tasks="libero_object:3")
    assert len(recs) == 5 and all(any(np.array_equal(r["image"], f["image"]) and r["t"] == f["t"] and
                                      r["episode"] == f["episode"] for f in full) for r in recs)
    vae = train_vae(VAETrainConfig(data=[p], out=str(tmp_path / "vae.pt"), vae=TINY_VAE, steps=2, batch=4,
                                   max_frames=20, val_frames=4, log_every=1, device="cpu"))
    ck = train_wam(WAMTrainConfig(data=[p], vae=vae, out=str(tmp_path / "wam"), model=TINY_WAM, steps=2, batch=8,
                                  eval_every=2, sample_steps=2, text_model=None, val_frac=0.2, device="cpu"))
    meta = tmp_path / "tasks.json"
    meta.write_text(json.dumps({"libero_object:3": {"instruction": "x", "object": "bowl", "target": "plate"}}))
    b = make_libero_wam(wam_kwargs={"checkpoint": ck, "device": "cpu", "sample_steps": 2},
                        dataset_kwargs={"paths": [p], "tasks": "libero_object:3"}, task_meta=str(meta),
                        train_tasks=["libero_object:3"], object_text=True)
    env, starts = b.make_vec_env(), b.train_sampler.sample(3, rng)
    obs = env.reset(starts)
    msg = b.interface.observation_message(obs[0], 0, None, False)[1]["text"]
    assert "Bowl: dx=" in msg and "Plate: dx=" in msg and b.max_turns == 1
    res = env.step([0, 1, 2], [np.array([3.0, 0.0, -2.0, -1.0])] * 3)
    assert all(r.obs.image.shape == (IMG, IMG, 3) and "success_prob" in r.info for r in res)
    assert all({"Bowl", "Plate"} <= {o["name"].capitalize() for o in r.obs.extras["objects"]} for r in res)
