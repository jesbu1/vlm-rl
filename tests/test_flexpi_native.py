"""Flex-π traces -> native chunk-WAM shards (scripts/flexpi_native.py), on a synthetic recorded trace."""
import importlib.util
import os

import numpy as np

spec = importlib.util.spec_from_file_location("flexpi_native", os.path.join(os.path.dirname(__file__), "..", "scripts",
                                                                            "flexpi_native.py"))
fn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fn)

NATIVE = {"agentview", "wrist", "eef", "eef_px", "rot", "fingers", "objects", "actions", "success", "t", "episode",
          "ep_env_name", "ep_instruction", "ep_kind", "ep_policy_ok", "ep_demo", "ep_start", "ep_noise", "ep_env_seed",
          "frame"}


def _cams():
    T = np.eye(4)
    T[:3, :3] = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
    T[:3, 3] = [0.0, 0.0, 1.0]
    return {"libero_spatial": {"K": np.array([[200.0, 0, 128], [0, 200.0, 128], [0, 0, 1]]), "cam_to_world": T,
                               "size": 256}}


def _trace(path, T=10):
    names = np.array(["akita_black_bowl_1", "plate_1", "wooden_cabinet_1", "main_table_plate_region",
                      "wooden_cabinet_1_top_region"])
    pos0 = np.array([[0.1, 0.0, 0.0], [0.0, 0.2, 0.0], [0.3, 0.3, 0.0], [0.0, 0.2, 0.0], [0.3, 0.3, 0.2]], np.float32)
    pos = np.repeat(pos0[None], T, 0)
    pos[6:, 0] += [0.0, 0.0, 0.05]                          # the bowl is lifted from step 7 on
    contact = np.zeros((T, 5), bool)
    contact[5:, 0] = True
    frame_t = np.arange(0, T + 1, 4)[:T // 4 + 1]
    nf = len(frame_t)
    state = np.zeros((nf, 8), np.float32)
    state[:, 0] = np.arange(nf) * 0.01
    state[:, 6:8] = [0.039, -0.039]
    np.savez_compressed(path, kind="branch", branch=2, group=12, suite="libero_spatial", task_id=3, demo=7, t=40,
                        instruction="put the bowl on the plate", controller="trust",
                        moves=np.array([[5.0, 0, 0, -1.0], [0, 3.0, 0, 0]], np.float32), move_steps=np.array([6, T]),
                        action=np.random.default_rng(0).uniform(-1, 1, (T, 7)).astype(np.float32), state=state,
                        frame_t=frame_t, agentview=np.zeros((nf, 256, 256, 3), np.uint8) + 50,
                        wrist=np.zeros((nf, 256, 256, 3), np.uint8) + 90, success=np.r_[np.zeros(T - 1), 1].astype(bool),
                        scene_names=names, goal_names=np.array(["akita_black_bowl_1", "main_table_plate_region"]),
                        movable_names=np.array(["akita_black_bowl_1", "plate_1"]), scene_pos0=pos0, scene_pos=pos,
                        contact=contact)


def test_convert_and_shard(tmp_path):
    src = str(tmp_path / "br00000.npz")
    _trace(src)
    r, e = fn.convert(src, _cams())
    n = len(r["t"])
    assert n == 3 and list(r["t"]) == [0, 4, 8]             # steps 8-9 are a partial block: dropped
    assert np.isfinite(r["actions"][:2]).all() and np.isnan(r["actions"][2]).all()
    assert r["agentview"] and fn.decode_jpeg(r["agentview"][0]).shape == (128, 128, 3)
    assert np.allclose(r["eef"][1], [1.0, 0, 0]) and np.allclose(r["fingers"][0], [3.9, -3.9], atol=1e-4)
    assert np.allclose(r["objects"][0], [[10.0, 0, 0], [0, 20.0, 0]])                     # goal object, target (cm)
    assert np.allclose(r["objects"][2, 0], [10.0, 0, 5.0])                                # lifted by row 2
    assert list(r["contact_any"]) == [False, True, False] and r["moved_cm"][1] > 4.9      # contact and lift in block 1
    assert list(r["cmd"]) == [0, 0, 1]                     # the second command starts at step 6
    assert e["kind"] == "flexpi_trust_branch" and e["branch_kind"] == "turn" and e["policy_ok"] == 0
    u, v = r["eef_px"][1]
    assert abs(u - (128 + 200 * 0.01 / 1.0) / 256) < 1e-4 and abs(v - 0.5) < 1e-4
    out = str(tmp_path / "shards" / "libero_spatial_03_000.npz")
    fn.save_shard(out, [(r, e), (r, e)], np.eye(3))
    with np.load(out) as d:
        assert set(d.files) == NATIVE                        # exactly the native keys: mixes with other shards
        assert len(d["eef"]) == 2 * n and list(d["episode"]) == [0] * n + [1] * n
        assert d["actions"].shape == (2 * n, 4, 7) and d["objects"].shape == (2 * n, 2, 3)
    x = fn.load_extras(out)
    assert x["objects_all"].shape == (2 * n, fn.K_MAX, 3) and np.isnan(x["objects_all"][:, 3:]).all()
    assert x["contact"].shape == (2 * n, 4, fn.K_MAX) and x["ep_moves"].shape == (2, fn.M_MAX, 4)
    assert list(x["ep_object_names"])[0].split("|") == ["akita_black_bowl_1", "plate_1", "wooden_cabinet_1"]
