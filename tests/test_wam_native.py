"""The native-chunk WAM (vlmrl/wam/native.py and the chunk / camera / steering extensions of vlmrl/wam): the trace
format, model shapes and steering inputs, and a tiny CPU training run on native traces."""
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from vlmrl.wam.data import EpisodeData
from vlmrl.wam.model import VAEConfig, WAMConfig, WAMDiT, alpha_bars, sample
from vlmrl.wam.native import BLOCK, NativeTrace, decode_frames, downsample, project_agentview, save_native
from vlmrl.wam.train import (ChunkTransitions, VAETrainConfig, WAMTrainConfig, compute_native_stats, native_targets,
                             train_vae, train_wam)

IMG = 32
TINY_VAE = VAEConfig(image_size=IMG, latent_channels=4, depth=2, width=8, res_blocks=0)
TINY = dict(d_model=32, heads=2, depth=2, num_timesteps=50)


def _traces(n=4, rows=7, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        name = ("libero_spatial:0", "libero_object:2")[i % 2]
        tr = NativeTrace(name, f"put the thing {i % 2} away", ("demo", "noised")[i % 2],
                         {"policy_ok": 1 - i % 2, "demo": i, "start": 0, "noise": -1.0})
        hand = np.array([0.0, 0.0, 100.0])
        for r in range(rows):
            frames = [rng.integers(0, 255, (IMG, IMG, 3), dtype=np.uint8) for _ in range(2)]
            tr.add_row(frames, hand, [0.4 + 0.01 * r, 0.6], [3.1, 0.0, 0.0], [4.0, -4.0],
                       [[5.0, 1.0, 90.0], [np.nan] * 3 if i == 3 else [10.0, 5.0, 85.0]], r == rows - 1 and i % 2 == 0,
                       r * BLOCK)
            if r < rows - 1:
                a = np.zeros((BLOCK, 7), np.float32)
                a[:, 0], a[:, 6] = 0.5, 1.0 if r >= 3 else -1.0
                tr.add_actions(a)
                hand = hand + [2.0, 0.0, -1.0]
        out.append(tr)
    return out


@pytest.fixture(scope="module")
def native_shards(tmp_path_factory):
    d = tmp_path_factory.mktemp("native")
    return d, [save_native(str(d / "a.npz"), _traces(4, seed=0), np.eye(3)),
               save_native(str(d / "b.npz"), _traces(2, seed=1), np.eye(3))]


def test_native_trace_format_roundtrip(native_shards):
    d, paths = native_shards
    data = EpisodeData.load(paths)
    assert data.n_episodes == 6 and len(data) == 6 * 7
    assert data.steps["actions"].shape == (42, BLOCK, 7) and data.steps["objects"].shape == (42, 2, 3)
    last = data.ep_first + data.ep_len - 1
    assert np.isnan(data.steps["actions"][last]).all() and np.isfinite(data.steps["actions"][data.ep_first]).all()
    assert decode_frames(data.steps["agentview"][:3]).shape == (3, IMG, IMG, 3)
    assert "agentview" not in EpisodeData.load(paths, images=False).steps
    assert data.instruction(1) == "put the thing 1 away" and set(data.eps["kind"]) == {"demo", "noised"}
    old = str(d / "old.npz")                       # a shard written before a field existed: filled with -1
    z = dict(np.load(paths[1]))
    z.pop("ep_env_seed", None)
    np.savez(old, **z)
    mixed = EpisodeData.load([paths[0], old], images=False)
    assert len(mixed.eps["env_seed"]) == mixed.n_episodes and (mixed.eps["env_seed"][-2:] == -1).all()
    img = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
    assert downsample(img, 2).shape == (2, 2, 3) and downsample(img, 2)[0, 0, 0] == round(img[:2, :2, 0].mean())


def test_native_model_shapes_and_steering_inputs():
    cfg = WAMConfig(latent_channels=4, latent_size=8, chunk=4, cameras=2, action_dim=7, state_dim=14, target_dim=5,
                    target2d_dim=4, code_slots=2, code_vocab=8, history=2, **TINY)
    m = WAMDiT(cfg).eval()
    B = 3
    z, a, s = torch.randn(B, 2, 4, 8, 8), torch.randn(B, 4, 7), torch.randn(B, 14)
    hist, past, st, text = torch.randn(B, 2, 2, 4, 8, 8), torch.randn(B, 1, 4, 7), torch.randn(B, 14), torch.randn(B, 384)
    t = torch.full((B,), 10)
    fz, fa, fs, logit = m(z, a, s, t, t, text, hist, past, st)
    assert fz.shape == z.shape and fa.shape == a.shape and fs.shape == s.shape and logit.shape == (B,)
    with torch.no_grad():                   # the image-space target and the codes start as no-ops (zero-init)
        ref = m(z, a, s, t, t, text, hist, past, st)[1]
        out = m(z, a, s, t, t, text, hist, past, st, target2d=torch.randn(B, 4),
                codes=torch.randint(0, 9, (B, 2)))[1]
    assert torch.allclose(ref, out)
    ab = alpha_bars(cfg)
    zz, ss, lg, _ = sample(m, ab, 2, "world", text, hist, past, st, action=a)
    assert zz.shape == (B, 2, 4, 8, 8) and ss.shape == (B, 14)
    *_, act = sample(m, ab, 2, "policy", text, hist, past, st, target=torch.randn(B, 5), target2d=torch.randn(B, 4))
    assert act.shape == (B, 4, 7)
    for blk in m.blocks:                    # adaLN-zero starts as the identity: make the conditioning matter
        torch.nn.init.normal_(blk.ada[-1].weight, std=0.05)
    g = torch.Generator().manual_seed(0)
    t3 = torch.randn(B, 5)
    *_, a1 = sample(m, ab, 2, "policy", text, hist, past, st, target=t3, generator=torch.Generator().manual_seed(0))
    *_, a2 = sample(m, ab, 2, "policy", text, hist, past, st, target=t3, generator=g, guidance=3.0)
    assert a2.shape == a1.shape and not torch.allclose(a1, a2)             # guidance on the 3-D target
    old = set(WAMDiT(WAMConfig(**TINY)).state_dict())          # a turn-level model has none of the new parameters
    assert not any(k.startswith(("cam_emb", "act_pos", "target2d", "codes")) for k in old)


def test_native_targets_and_projection():
    t3, t2 = native_targets(np.array([[10.0, 0.0, -5.0]]), np.array([[0.75, 0.25]]), np.array([1.0]))
    assert np.allclose(t3, [[1.0, 0.0, -0.5, -1.0, 1.0]])                 # LIBERO +1 (close) -> -1 (close)
    assert np.allclose(t2, [[0.5, -0.5, -1.0, 1.0]])
    # a camera at the origin looking along -z (MuJoCo), 90-degree field of view
    sim = NS(model=NS(camera_name2id=lambda n: 0, cam_fovy=np.array([90.0])),
             data=NS(cam_xpos=np.zeros((1, 3)), cam_xmat=np.eye(3).reshape(1, 9)))
    env = NS(env=NS(sim=sim))
    uv = project_agentview(env, np.array([[0.0, 0.0, -1.0], [1.0, 0.0, -1.0], [0.0, 1.0, -1.0]]))
    assert np.allclose(uv, [[0.5, 0.5], [1.0, 0.5], [0.5, 0.0]])          # right -> u up; up -> v down (row 0)


def _native_cfg(d, paths, vae):
    return WAMTrainConfig(data=paths, vae=vae, out=str(d / "wam"), model=WAMConfig(value_head=True, **TINY), steps=2,
                          batch=8, eval_every=2, sample_steps=2, text_model=None, val_frac=0.3, device="cpu",
                          native=True, chunk=2 * BLOCK, goal_horizon=2, cam_dropout=0.5)


@pytest.fixture(scope="module")
def native_ckpt(native_shards):
    d, paths = native_shards
    vae = train_vae(VAETrainConfig(data=paths, out=str(d / "vae.pt"), vae=TINY_VAE, steps=2, batch=4, max_frames=40,
                                   val_frames=4, log_every=1, device="cpu"))
    return train_wam(_native_cfg(d, paths, vae)), vae


def test_native_wam_trains_on_traces(native_shards, native_ckpt):
    d, paths = native_shards
    cfg = _native_cfg(d, paths, native_ckpt[1])
    ck = torch.load(native_ckpt[0], map_location="cpu", weights_only=False)
    mc = ck["model_cfg"]
    assert (mc["chunk"], mc["cameras"], mc["action_dim"], mc["state_dim"], mc["target2d_dim"]) == (8, 2, 7, 14, 4)
    log = [__import__("json").loads(x) for x in open(d / "wam" / "log.jsonl")]
    assert {"val/policy_3d_act_err", "val/world_hand_err_cm", "val/value_mae"} <= set(log[-1])
    data = EpisodeData.load(paths, images=False, latents=ck["vae_tag"], cameras=["agentview", "wrist"])
    tr = ChunkTransitions(data, WAMConfig(**mc), cfg, compute_native_stats(data, cfg), ck["text_table"], "cpu")
    # rows with a whole chunk and the row a chunk later: 7 rows, chunk of 2 rows -> rows 0..4 of each trace
    assert len(tr) == 6 * 5 and tr.act.shape == (30, 8, 7) and tr.past.shape == (30, 1, 8, 7)
    assert set(tr.label_ok.tolist()) == {0.0, 1.0} and tr.value_ok.sum() > 0
    b = tr.batch(torch.arange(8))
    assert b["history"].shape[:3] == (8, 2, 2) and b["z"].shape[:2] == (8, 2)
    assert ((b["target"][:, -1] > 0).float() + (b["target2d"][:, -1] > 0).float() <= 1).all()
    cfg2 = _native_cfg(d, paths, native_ckpt[1])
    cfg2.steer_label_kinds = ["noised"]           # the noised traces: labels for steered samples only
    tr2 = ChunkTransitions(data, WAMConfig(**mc), cfg2, compute_native_stats(data, cfg2), ck["text_table"], "cpu")
    assert tr2.steer_ok.min() == 1 and tr2.label_ok.min() == 0
    b = tr2.batch(torch.arange(30))
    steered = (b["target"][:, -1] > 0) | (b["target2d"][:, -1] > 0)
    assert (b["goal_ok"][steered] == 1).all() and torch.equal(b["goal_ok"][~steered], b["label_ok"][~steered])
    cfg2.unsteered_kinds = ["noised"]             # demos: no longer unsteered labels (still steered ones)
    tr3 = ChunkTransitions(data, WAMConfig(**mc), cfg2, compute_native_stats(data, cfg2), ck["text_table"], "cpu")
    assert tr3.label_ok.max() == 0 and tr3.steer_ok.min() == 1


def test_native_wam_steers_imagines_and_serves_the_mover(native_ckpt):
    from vlmrl.flexpi.steer import Steer
    from vlmrl.wam.native_wam import NativeWAM, NativeWAMRuntime, imagine_moves
    rng = np.random.default_rng(0)
    cam = {"pos": np.array([0.0, 0.0, 2.0]), "mat": np.eye(3), "f": 1.0}         # looking down at the table
    obs = [{"frames": [rng.integers(0, 255, (IMG, IMG, 3), dtype=np.uint8) for _ in range(2)],
            "state": np.r_[np.array([0.0, 0.0, 100.0]) + i, [3.1, 0, 0], [4.0, -4.0], [5, 1, 90, 10, 5, 85]].astype(np.float32),
            "cam": cam} for i in range(3)]
    w = NativeWAM(native_ckpt[0], device="cpu", sample_steps=2, policy_steps=2)
    st = w.init(obs, ["put the thing 0 away"] * 3)
    assert st[0]["z"].shape[:2] == (2, 2) and st[0]["past"].shape == (8, 7)
    for mode in ("3d", "2d", "none"):
        c = w.policy(st, np.full((3, 3), 5.0), np.array([1.0, -1.0, 0.0]), mode)
        assert c.shape == (3, 8, 7) and np.isin(c[..., 6], [-1.0, 1.0]).all() and np.abs(c[..., :6]).max() <= 1
    nxt, ex = w.world(st, c)
    assert len(nxt) == 3 and ex["state"].shape == (3, 14) and 0 <= ex["value"].min() <= ex["value"].max() <= 1
    assert torch.equal(nxt[0]["z"][0], st[0]["z"][1]) and nxt[0]["frame"].shape == (IMG, IMG, 3)
    end, info = imagine_moves(w, st, np.stack([s["state"][:3] for s in st]) + [3.0, 0.0, -2.0], [1.0, 0.0, -1.0],
                              max_chunks=2, tol_cm=1e9)
    assert info["reached"][1] and info["chunks"][1] == 1 and info["chunks"].max() <= 2      # no grip asked: reached
    assert all(r == (np.sign(e["past"][-1, 6]) == g) for r, e, g in zip(info["reached"], end, [1.0, 0.0, -1.0]) if g)
    for proj in ("trust", "project"):                  # Flex-π's recipe on our chunks
        c2 = w.policy(st, np.full((3, 3), 5.0), np.array([1.0, -1.0, 0.0]), "none", project=proj)
        assert c2.shape == (3, 8, 7) and (c2[:2, :, 6] == [[1.0], [-1.0]]).all()
    for proj in ("flow", "flowsoft", "flowhold"):      # flow-reversal steering
        c3 = w.policy(st, np.full((3, 3), 5.0), np.array([1.0, -1.0, 0.0]), "none", project=proj)
        assert c3.shape == (3, 8, 7) and np.isfinite(c3).all() and (c3[:2, :, 6] == [[1.0], [-1.0]]).all()
    from vlmrl.flexpi.steer import GAIN, SPEED, steps_for
    cp = w.policy(st, np.full((3, 3), 5.0), None, "none", project="project", seg=None)
    nst = int(steps_for(np.linalg.norm([0.05] * 3), SPEED, 8))
    assert np.allclose(cp[:, :nst, :3].sum(1) * GAIN, 0.05, atol=2e-3) and np.allclose(cp[:, nst:, :3], 0.0)
    tr = []
    end2, info2 = imagine_moves(w, st, np.stack([s["state"][:3] for s in st]) + [3.0, 0.0, -2.0], [1.0, 0.0, -1.0],
                                max_chunks=2, project="trust", trace=tr)
    assert info2["chunks"].max() <= 3 and len(tr) >= 1 and all(len(t[0]) == len(t[1]) for t in tr)
    wf = NativeWAM(native_ckpt[0], device="cpu", sample_steps=2, policy_steps=2, fixed_noise=True)
    sf = wf.init([obs[0]] * 2, ["put the thing 0 away"] * 2)
    f1 = wf.policy(sf, np.full((2, 3), 5.0), np.zeros(2), "3d", project="trust")
    f2 = wf.policy(sf[:1], np.full((1, 3), 5.0), np.zeros(1), "3d", project="trust")
    assert np.array_equal(f1[0], f1[1]) and np.allclose(f1[0], f2[0], atol=1e-5)   # fixed noise: a function of the inputs
    # the loop closed on the plan (the chunks' displacement under the gain model): one projected chunk gets there
    _, info3 = imagine_moves(w, st, np.stack([s["state"][:3] for s in st]) + [3.0, 0.0, -2.0], [1.0, 0.0, -1.0],
                             max_chunks=2, project="trust", track="plan")
    assert info3["reached"].all() and info3["chunks"][1] == 1
    rt = NativeWAMRuntime(native_ckpt[0], device="cpu", policy_steps=2)
    reqs = [{**o, "prev": None} for o in obs[:2]] + [{**obs[2], "prev": (obs[0]["frames"], c[0])}]
    out = rt.chunks(reqs, ["x"] * 3, Steer(disp=np.full((3, 3), 0.05), n=np.full(3, 8), grip=np.ones(3), method="wam2d"))
    assert len(out) == 3 and out[0].shape == (8, 7) and rt.horizon == 8
    assert len(rt.chunks(reqs, ["x"] * 3, None)) == 3                         # unsteered
    tc = rt.chunks(reqs, ["x"] * 3, Steer(disp=np.full((3, 3), 0.05), n=np.full(3, 8), grip=np.ones(3), method="wamtrust"))
    assert len(tc) == 3 and (np.stack(tc)[..., 6] == 1.0).all()
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location("lnp2", os.path.join(os.path.dirname(__file__), "..", "scripts",
                                                                       "libero_native_probe.py"))
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    rec = [(obs[0], c[0], None), (obs[1], c[1][:5], None)]          # a real move of two chunks, the last one short
    e1h, e1o, eth, eto, p_real, v_real, tf_end = probe.chunk_errors(w, rec, obs[2], "put the thing 0 away")
    assert len(tf_end) == 14
    assert len(e1h) == len(e1o) == len(eth) == len(eto) == 2 and probe._pad(c[1][:5], 8).shape == (8, 7)
    assert 0 <= p_real <= 1 and 0 <= v_real <= 1                    # the heads on the real outcome


def test_native_wam_drives_the_libero_wam_env(native_shards, native_ckpt, tmp_path):
    """env=libero_wam with the native adapter: start records from demonstration rows, several imagined moves per
    episode, observations the LIBERO text interface reads, and the value-first reward on the trajectories."""
    import json

    from vlmrl.envs.libero_wam import make_libero_wam
    from vlmrl.rewards import build_reward
    from vlmrl.types import Trajectory, Turn
    from vlmrl.wam.native import native_records
    d, paths = native_shards
    recs = native_records(paths, tasks="libero_spatial:0", max_records=4)
    assert len(recs) == 4 and recs[0]["frames"][1].shape == (IMG, IMG, 3) and recs[0]["native_state"].shape == (14,)
    assert recs[0]["object_offset"].shape == (3,) and recs[0]["state"].shape == (4,)
    meta = tmp_path / "tasks.json"
    meta.write_text(json.dumps({"libero_spatial:0": {"instruction": "x", "object": "bowl", "target": "plate"}}))
    b = make_libero_wam(wam="vlmrl.wam.native_wam:make_native_wam",
                        wam_kwargs={"checkpoint": native_ckpt[0], "device": "cpu", "sample_steps": 2, "policy_steps": 2,
                                    "max_chunks": 2, "vlm_size": 48},
                        dataset_loader="vlmrl.wam.native:native_records",
                        dataset_kwargs={"paths": paths, "tasks": "libero_spatial:0"}, task_meta=str(meta),
                        train_tasks=["libero_spatial:0"], object_text=True, wam_max_turns=3)
    env, starts = b.make_vec_env(), b.train_sampler.sample(2, np.random.default_rng(0))
    obs = env.reset(starts)
    assert "Bowl: dx=" in b.interface.observation_message(obs[0], 0, None, False)[1]["text"] and b.max_turns == 3
    a = np.array([3.0, 0.0, -2.0, -1.0])
    res = env.step([0, 1], [a, a])
    assert all(r.obs.image.shape == (48, 48, 3) and {"value", "success_prob"} <= set(r.info) for r in res)
    assert all(np.asarray(r.obs.extras["object_offset"]).shape == (3,) for r in res)
    trajs = [Trajectory(group_id=0, start_state=s, turns=[Turn(o, "{}", a, r)], end_reason="max_turns")
             for s, o, r in zip(starts, obs, res)]
    (scores,) = build_reward("pref_wam_value_reach")([trajs])
    assert len(scores) == 2
    bt = make_libero_wam(wam="vlmrl.wam.native_wam:make_native_wam",     # the simulator's wamtrust executor, plan stop
                         wam_kwargs={"checkpoint": native_ckpt[0], "device": "cpu", "sample_steps": 2, "policy_steps": 2,
                                     "max_chunks": 2, "vlm_size": 48, "mode": "none", "project": "trust",
                                     "track": "plan"},
                         dataset_loader="vlmrl.wam.native:native_records",
                         dataset_kwargs={"paths": paths, "tasks": "libero_spatial:0"}, task_meta=str(meta),
                         train_tasks=["libero_spatial:0"], object_text=True, wam_max_turns=3)
    et = bt.make_vec_env()
    et.reset(starts)
    rt = et.step([0, 1], [a, a])
    assert all(1 <= r.info["chunks"] <= 3 for r in rt)                  # 1 move chunk (plan) + the grip chunk


def test_native_probe_summarizes_sensitivity_and_rankings():
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location("lnp", os.path.join(os.path.dirname(__file__), "..", "scripts",
                                                                      "libero_native_probe.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    k = m.keys(1.0, 0.4, np.zeros(3), np.array([3.0, 4.0, 0.0]), np.array([3.0, 4.0, 2.0]))
    assert k["value_reach"] == (1.0, 0.4, -2.0, -5.0) and k["obj_reach"] == (1.0, -2.0, -5.0)

    def row(move, succ, moves, value, herr, hother):
        return {"state": "s", "task": "t", "move": move, "truth_success": succ, "truth_neg_moves": -moves,
                "truth_neg_ref_dist": -herr * 3,
                "hand_err": herr, "hand_err_other": hother, "obj_err": 1.0, "obj_err_other": 2.0,
                "obj_moved_real": 0.0, "hand_moved_real": 5.0, "chunks": 2,
                "wam/value_reach": (0.0, value, -3.0, -1.0), "wam/value": (value,), "wam/obj_reach": (0.0, -3.0, -1.0),
                "real/obj_reach": (0.0, -3.0, -1.0), "action_align": 1.0 if move == "expert" else 0.1}
    s = m.summarize([row("expert", 1.0, 3, 0.9, 1.0, 5.0), row("half", 1.0, 5, 0.5, 2.0, 4.0),
                     row("random", 0.0, float("inf"), 0.1, 6.0, 3.0)])
    r = s["rank_vs_success_then_moves"]
    assert r["wam/value"] == {"accuracy": 1.0, "pairs": 3} and r["wam/obj_reach"]["accuracy"] == 0.5
    assert s["rank_vs_reference_distance"]["wam/value"]["pairs"] == 3
    assert s["hand_closer_to_own"] == 2 / 3 and s["moved_object"]["moves"] == 0
    # discrimination by the real outcomes' gap: "a" moved its object 12 cm from "b"'s outcome, imagined near its own
    pr = [{"state": "s", "move": "a", "obj_moved_real": 12.0, "real_obj": [12.0, 0, 0], "imag_obj": [10.0, 0, 0]},
          {"state": "s", "move": "b", "obj_moved_real": 0.0, "real_obj": [0.0, 0, 0], "imag_obj": [9.0, 0, 0]},
          {"state": "s", "move": "c", "obj_moved_real": 3.0, "real_obj": [3.0, 0, 0], "imag_obj": [0.0, 0, 0]}]
    pc = m.pair_closer(pr)
    assert pc["gt10cm"] == {"closer_to_own": 1.0, "pairs": 1} and pc["gt5cm"] == {"closer_to_own": 1.0, "pairs": 3}
    assert pc["gt0cm"] == {"closer_to_own": 0.75, "pairs": 4}          # c's imagined object is nearer b's outcome
    for r, tf in zip(pr, ([11.0, 0, 0], [0.0, 0, 0], [3.0, 0, 0])):  # imagined given the executed chunks
        r["tf_imag_obj"] = tf
    assert m.pair_closer(pr, "tf_imag_obj")["gt0cm"] == {"closer_to_own": 1.0, "pairs": 4}


def test_invert_then_sample_returns_the_action():
    """DDIM inversion with exact (fixed-point) steps and the forward pass from its noise land back on the action."""
    from vlmrl.wam.model import invert
    cfg = WAMConfig(latent_channels=4, latent_size=8, chunk=4, cameras=2, action_dim=7, state_dim=14, target_dim=5,
                    history=2, **TINY)
    m = WAMDiT(cfg).eval()
    for blk in m.blocks:
        torch.nn.init.normal_(blk.ada[-1].weight, std=0.02)
    B = 2
    hist, past, st, text = torch.randn(B, 2, 2, 4, 8, 8), torch.randn(B, 1, 4, 7), torch.randn(B, 14), torch.randn(B, 384)
    noise = (torch.randn(B, 2, 4, 8, 8), torch.randn(B, 14))
    ab = alpha_bars(cfg)
    a0 = torch.randn(B, 4, 7) * 0.5
    err = {}
    for iters in (0, 5):
        zz = invert(m, ab, 6, a0, text, hist, past, st, noise, exact_iters=iters)
        *_, back = sample(m, ab, 6, "policy", text, hist, past, st, action_init=zz, obs_noise=noise)
        err[iters] = (back - a0).abs().max().item()
    assert err[5] < 1e-3 and err[5] <= err[0]


def test_advantage_quantiles_and_the_contact_fine_tune(native_shards, native_ckpt, monkeypatch, capsys):
    """scripts/wam_advantage.py writes per-row quantiles next to the shards; a fine-tune adds the q input (a no-op at
    first), trains with every chunk a policy label, the world samples skewed to high noise and contact weighted."""
    import importlib.util
    import os
    import sys
    from vlmrl.wam.train import side_path
    d, paths = native_shards
    spec = importlib.util.spec_from_file_location("wadv", os.path.join(os.path.dirname(__file__), "..", "scripts",
                                                                       "wam_advantage.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(sys, "argv", ["x", "--wam", native_ckpt[0], "--data", ",".join(paths), "--tag", "t", "--steps", "2"])
    m.main()
    q = np.load(side_path(paths[0], "adv", "t"))
    assert q.shape == (28,) and np.nanmin(q) >= 0 and np.nanmax(q) <= 1
    cfg = _native_cfg(d, paths, native_ckpt[1])
    cfg.init, cfg.out, cfg.adv_tag, cfg.world_t_power, cfg.moved_weight, cfg.moved_obj_weight = (
        native_ckpt[0], str(d / "wam_adv"), "t", 2.0, 4.0, 3.0)
    ck = torch.load(train_wam(cfg), map_location="cpu", weights_only=False)
    assert ck["model_cfg"]["adv_input"] and any(k.startswith("adv.") for k in ck["model"])
    mc = WAMConfig(**ck["model_cfg"])
    model = WAMDiT(mc).eval()
    model.load_state_dict(ck["model"])
    B = 2
    hist, past, st, text = torch.randn(B, 2, 2, 4, 8, 8), torch.randn(B, 1, 8, 7), torch.randn(B, 14), torch.randn(B, 384)
    *_, act = sample(model, alpha_bars(mc), 2, "policy", text, hist, past, st, adv=torch.tensor([[1.0, 1.0]] * B),
                     adv_guidance=1.5)
    assert act.shape == (B, 8, 7)


def test_self_forcing_trains_the_world_mode_on_its_own_rollouts(native_shards, native_ckpt):
    """Self-forcing: the chunks before a row in its trace; the model's rollout of them replaces the real context of
    the first ``p_rollout`` of the batch (the frames pushed into the history, the predicted state, the executed chunk
    as the previous one); a fine-tune trains with it and logs the open-loop rollout errors."""
    import os

    from vlmrl.wam.train import self_forced, wam_loss, world_rollout
    d, paths = native_shards
    ck = torch.load(native_ckpt[0], map_location="cpu", weights_only=False)
    cfg = _native_cfg(d, paths, native_ckpt[1])
    cfg.p_rollout, cfg.rollout_chunks, cfg.rollout_steps = 0.5, 3, 2
    mc = WAMConfig(**ck["model_cfg"])
    data = EpisodeData.load(paths, images=False, latents=ck["vae_tag"], cameras=["agentview", "wrist"])
    tr = ChunkTransitions(data, mc, cfg, compute_native_stats(data, cfg), ck["text_table"], "cpu")
    # transitions 0..4 are rows 0..4 of the first trace, a chunk 2 rows: row 4's chain is rows 0, 2, 4
    assert tr.chain(torch.tensor([4, 0]), 3).tolist() == [[-1, 0, 2, 4], [-1, -1, -1, 0]]
    model = WAMDiT(mc)
    model.load_state_dict(ck["raw"])
    ab = alpha_bars(mc)
    ch = tr.chain(torch.tensor([4, 2]), 2)
    _, _, _, preds = world_rollout(model, tr, ch, torch.tensor([2, 1]), ab, 2, tr.text[[4, 2]])
    assert preds.shape == (2, 2, 14) and torch.isnan(preds[1, 0]).all() and torch.isfinite(preds[0]).all()
    idx = torch.tensor([4, 2, 0, 3])
    b = tr.batch(idx)
    real_hist, real_state = b["history"].clone(), b["state"].clone()
    torch.manual_seed(0)
    b = self_forced(model, tr, idx, b, ab, cfg)
    assert b["rolled"].tolist() == [True, True, False, False]      # row 0 has no chunk before it
    assert torch.equal(b["history"][1, 0], real_hist[1, 0]) and not torch.equal(b["history"][1, -1], real_hist[1, -1])
    assert torch.equal(b["past"][1], tr.past[2]) and not torch.equal(b["state"][1], real_state[1])
    assert torch.equal(b["history"][2:], real_hist[2:])
    loss, _ = wam_loss(model, b, ab, cfg)
    assert torch.isfinite(loss)
    cfg.init, cfg.out = native_ckpt[0], str(d / "wam_sf")
    train_wam(cfg)
    log = [__import__("json").loads(x) for x in open(d / "wam_sf" / "log.jsonl")]
    assert {"val/roll1_obj_err_cm", "val/roll2_hand_err_cm", "val/roll2_moved_obj_err_cm"} <= set(log[-1])
    cfg.out, cfg.split_batch, cfg.world_only_kinds = str(d / "wam_split"), True, ["noised"]   # fixed policy / world shares
    train_wam(cfg)
    assert os.path.exists(d / "wam_split" / "wam.pt")


def test_recorded_commands_steer_the_distilled_policy(native_shards, native_ckpt, tmp_path):
    """Flex-π traces with extras (``scripts/flexpi_native.py``): the command in progress at each row becomes the 3-D
    steering target (the hand where the command started plus the move, VLM frame -> world) of the chunks inside it,
    always steered, never unsteered; ``distill_rows`` adds them to every batch next to the fixed policy share."""
    import shutil

    from vlmrl.flexpi.server import VLM_TO_WORLD
    from vlmrl.wam.train import command_targets
    d, paths = native_shards
    src = str(tmp_path / "fp.npz")
    shutil.copy(paths[0], src)
    z = np.load(src)
    E = len(z["ep_kind"])
    cmd = np.tile(np.array([0, 0, 0, 0, 1, 1, -1], np.int8), E)                    # 7 rows per trace, t = 4 r
    moves = np.full((E, 4, 4), np.nan, np.float32)
    moves[:, 0], moves[:, 1] = [3.0, 0.0, -2.0, 0.0], [0.0, 4.0, 0.0, -1.0]
    steps = np.full((E, 4), -1, np.int32)
    steps[:, :2] = [16, 24]
    with open(src + ".extras", "wb") as f:
        np.savez(f, cmd=cmd, ep_moves=moves, ep_move_steps=steps)
    c = command_targets([src, paths[1]])
    n0 = len(z["episode"])
    assert len(c["cmd_id"]) == n0 + len(np.load(paths[1])["episode"]) and (c["cmd_id"][n0:] == -1).all()
    eef = z["eef"]
    assert np.allclose(c["cmd_tgt"][0], eef[0] + VLM_TO_WORLD @ [3.0, 0.0, -2.0], atol=1e-4)
    assert np.allclose(c["cmd_tgt"][4], eef[4] + VLM_TO_WORLD @ [0.0, 4.0, 0.0], atol=1e-4)    # started at t = 16
    assert c["cmd_grip"][4] == -1.0 and c["cmd_grip"][0] == 0.0
    cfg = _native_cfg(d, [src, paths[1]], native_ckpt[1])
    cfg.init, cfg.out, cfg.split_batch, cfg.distill_rows, cfg.world_only_kinds = (
        native_ckpt[0], str(tmp_path / "distill"), True, 2, ["noised"])
    cfg.batch, cfg.p_rollout = 8, 0.0
    train_wam(cfg)                                   # (also caches the copy's latents)
    ck = torch.load(native_ckpt[0], map_location="cpu", weights_only=False)
    data = EpisodeData.load(cfg.data, images=False, latents=ck["vae_tag"], cameras=["agentview", "wrist"])
    data.steps.update(command_targets(cfg.data))
    tr = ChunkTransitions(data, WAMConfig(**ck["model_cfg"]), cfg, compute_native_stats(data, cfg), ck["text_table"],
                          "cpu")
    # chunks of 2 rows inside a command: rows 0-2 (command 0) and 4 (command 1) of each of the first shard's traces
    assert int(tr.cmd.sum()) == 4 * E and (tr.steer_ok[tr.cmd] == 1).all()
    b = tr.batch(torch.nonzero(tr.cmd).squeeze(1))
    assert (b["target"][:, -1] == 1).all() and (b["target2d"][:, -1] == 0).all() and (b["goal_ok"] == 1).all()


def test_policy_self_forcing_rolls_policy_rows_out(native_shards, native_ckpt):
    """split_batch + p_rollout_policy: the last policy rows get the model's own rollout context (and stay policy
    samples); the world rows' self-forcing is unchanged."""
    from vlmrl.wam.train import self_forced
    d, paths = native_shards
    ck = torch.load(native_ckpt[0], map_location="cpu", weights_only=False)
    cfg = _native_cfg(d, paths, native_ckpt[1])
    cfg.p_rollout, cfg.p_rollout_policy, cfg.rollout_chunks, cfg.rollout_steps = 0.25, 0.5, 3, 2
    mc = WAMConfig(**ck["model_cfg"])
    data = EpisodeData.load(paths, images=False, latents=ck["vae_tag"], cameras=["agentview", "wrist"])
    tr = ChunkTransitions(data, mc, cfg, compute_native_stats(data, cfg), ck["text_table"], "cpu")
    model = WAMDiT(mc)
    model.load_state_dict(ck["raw"])
    idx = torch.tensor([4, 2, 0, 3, 9, 8, 4, 2])                # 4 world rows, then 4 policy rows
    b = tr.batch(idx)
    b["world"] = torch.arange(8) < 4
    real = b["history"].clone()
    b = self_forced(model, tr, idx, b, alpha_bars(mc), cfg)
    assert b["rolled"].tolist() == [True, True, False, False, False, False, False, False]
    rp = b["rolled_policy"]
    assert not rp[:4].any() and 1 <= int(rp.sum()) <= 2                         # 2 of the 4 policy rows, at random
    assert all(not torch.equal(b["history"][i, -1], real[i, -1]) for i in torch.nonzero(rp).squeeze(1).tolist())
    assert all(torch.equal(b["history"][i], real[i]) for i in range(4, 8) if not rp[i])
    cfg.out, cfg.split_batch, cfg.world_only_kinds = str(d / "wam_psf"), True, ["noised"]
    train_wam(cfg)
