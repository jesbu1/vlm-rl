"""Remote environments and WAMs over HTTP (vlmrl/envs/remote.py) against a toy in-process server, and the LIBERO text
interface (vlmrl/envs/libero.py)."""
import socket
import threading

import numpy as np

from vlmrl.envs.libero import LiberoTextInterface, TaskStarts, parse_tasks
from vlmrl.envs.remote import RemoteVecEnv, RemoteWAM, obs_to_dict, pack, serve, unpack
from vlmrl.envs.world_model import WorldModelVecEnv
from vlmrl.types import Obs


def test_pack_roundtrip():
    msg = {"a": np.arange(6, dtype=np.float32).reshape(2, 3), "b": [1, "x", None, {"c": np.ones(2, bool)}],
           "d": np.float32(1.5), "e": (np.int64(3),)}
    out = unpack(pack(msg))
    assert np.array_equal(out["a"], msg["a"]) and out["a"].dtype == np.float32
    assert out["b"][:3] == [1, "x", None] and out["b"][3]["c"].dtype == bool
    assert out["d"] == 1.5 and out["e"] == [3]


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _Toy:
    """A 1-D world: the state is a position, a move adds to it; frames show it as a brightness."""

    def __init__(self):
        self.pos = {}

    def frame(self, x):
        return np.full((4, 4, 3), int(np.clip(x * 10, 0, 255)), np.uint8)

    def wam_init(self, msg):
        ids = []
        for s in msg["start_states"]:
            i = len(self.pos)
            self.pos[i] = float(s["x"])
            ids.append(i)
        return {"ids": ids, "frames": [self.frame(self.pos[i]) for i in ids]}

    def wam_step(self, msg):
        for i, a in zip(msg["ids"], msg["actions"]):
            self.pos[i] += float(a[0])
        ids = msg["ids"]
        return {"ids": ids, "frames": [self.frame(self.pos[i]) for i in ids],
                "extras": {"done": np.array([self.pos[i] >= 3 for i in ids]), "success": np.array([self.pos[i] >= 3 for i in ids])}}

    def env_reset(self, msg):
        self.pos = {k: float(s["x"]) for k, s in enumerate(msg["start_states"])}
        return {"obs": [obs_to_dict(Obs(self.frame(x), np.array([x]), {"x": x})) for x in self.pos.values()]}

    def env_step(self, msg):
        res = []
        for i, a in zip(msg["ids"], msg["actions"]):
            self.pos[i] += float(a[0])
            res.append({"obs": obs_to_dict(Obs(self.frame(self.pos[i]), np.array([self.pos[i]]), {})),
                        "reward": float(self.pos[i] >= 3), "terminated": self.pos[i] >= 3, "info": {"success": self.pos[i] >= 3}})
        return {"results": res}


def test_remote_wam_and_vecenv():
    toy, port = _Toy(), _free_port()
    routes = {"/wam/init": toy.wam_init, "/wam/step": toy.wam_step, "/env/reset": toy.env_reset, "/env/step": toy.env_step}
    threading.Thread(target=serve, args=(routes, port, "127.0.0.1"), daemon=True).start()
    import time
    time.sleep(0.3)
    url = f"http://127.0.0.1:{port}"
    env = WorldModelVecEnv(RemoteWAM(url), carry_keys=("goal",))
    obs = env.reset([{"x": 0.0, "goal": "g"}, {"x": 2.0}])
    assert obs[0].extras["goal"] == "g" and obs[1].image[0, 0, 0] == 20
    res = env.step([0, 1], [np.array([1.0]), np.array([1.0])])
    assert not res[0].terminated and res[1].terminated and res[1].info["success"] and res[1].obs.image[0, 0, 0] == 30
    venv = RemoteVecEnv(url)
    o = venv.reset([{"x": 1.0}])
    assert o[0].state[0] == 1.0 and o[0].extras["x"] == 1.0
    r = venv.step([0], [np.array([2.5])])[0]
    assert r.terminated and r.reward == 1.0 and r.obs.state[0] == 3.5


def test_libero_interface_and_tasks():
    it = LiberoTextInterface()
    a = it.parse_action('The bowl is left. {"dx": -3.5, "dy": 2, "dz": 0, "grip": "close"}')
    assert np.allclose(a, [-3.5, 2.0, 0.0, -1.0])
    assert np.allclose(it.parse_action(it.format_action([1.0, -2.0, 0.5, 1.0])), [1.0, -2.0, 0.5, 1.0])
    assert it.parse_action("no move") is None
    assert "Task: put the bowl on the plate." in it.system_prompt({"instruction": "put the bowl on the plate"})
    msg = it.observation_message(Obs(np.zeros((8, 8, 3), np.uint8), np.array([1, 2, 3, 0.2]), {"moved": [1, 0, 0]}), 1, None, False)
    assert "Gripper: closed" in msg[1]["text"] and "dx=+1.0" in msg[1]["text"]
    assert parse_tasks(["libero_goal:0", "libero_10:2-4"]) == [("libero_goal", 0), ("libero_10", 2), ("libero_10", 3), ("libero_10", 4)]
    st = TaskStarts([("libero_goal", 0)], {"libero_goal:0": "x"}, "demo", n=5).sample(3, np.random.default_rng(0))
    assert all(s["suite"] == "libero_goal" and 0 <= s["demo"] < 5 and s["instruction"] == "x" for s in st)


def test_libero_object_text_and_bc_starts():
    it = LiberoTextInterface(object_text=True)
    o = Obs(np.zeros((8, 8, 3), np.uint8), np.array([1, 2, 3, 1.0]),
            {"objects": [{"name": "akita black bowl", "offset": [3.0, -1.0, -20.0]}]})
    assert "Akita black bowl: dx=+3.0, dy=-1.0, dz=-20.0" in it.observation_message(o, 0, None, False)[1]["text"]
    assert "objects are relative to the gripper" in it.system_prompt({"instruction": "x"})
    st = TaskStarts([("libero_goal", 0)], {"libero_goal:0": "x"}, "demo", controller="straight").sample(2, np.random.default_rng(0))
    assert all(s["controller"] == "straight" for s in st)


def _script(name):
    import importlib.util
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location(name, os.path.join(root, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_libero_eval_summary_categories_and_plateau():
    m = _script("libero_eval_summary")
    assert [m.category(t) for t in ("libero_spatial:3", "libero_object:8", "libero_spatial_swap:2", "libero_object_swap:0",
                                    "libero_spatial_object:1", "libero_spatial_lan:6")] == \
        ["train_tasks", "heldout_tasks", "pro_positions", "pro_positions", "pro_objects", "pro_language"]
    rows = [{"step": 0, "eval/task/libero_spatial:0/success": 0.5, "eval/task/libero_spatial:8/success": 0.0}]
    assert m.summarize(rows) == [{"step": 0, "heldout_tasks": 0.0, "train_tasks": 0.5}]
    rising = [{"step": s, "train_tasks": s / 300, "heldout_tasks": 0.1} for s in range(0, 301, 10)]
    flat = [{"step": s, "train_tasks": 0.5, "heldout_tasks": 0.1} for s in range(0, 301, 10)]
    assert not m.plateau(rising) and m.plateau(flat) and not m.plateau(flat[:10])


def test_collect_move_mix():
    m = _script("flexpi_collect")
    rng = np.random.default_rng(0)
    e = np.array([10.0, 0.0, -2.0, -1.0])
    assert np.allclose(m._move("clean", e, rng, 3.0), e)
    d = m._move("dart", e, rng, 3.0)
    assert d[3] == e[3] and not np.allclose(d[:3], e[:3])
    moves = [m._move("explore", e, rng, 3.0) for _ in range(200)]
    norms = np.array([np.linalg.norm(x[:3]) for x in moves])
    assert np.all(norms <= 15.0 + 1e-6) and np.mean([np.allclose(x, e) for x in moves]) > 0.2


def test_libero_wam_start_records(tmp_path):
    import json
    from vlmrl.envs.libero_wam import StartRecords
    rec = lambda d, i: {"task": "libero_goal:0", "index": i, "demo": d, "instruction": "x", "ref_action": [1, 0, 0, 1],
                        "state": [0, 0, 0, 1], "objects": []}
    (tmp_path / "index.json").write_text(json.dumps({"tasks": {"libero_goal:0": [rec(d, i) for i, d in
                                                                                  enumerate([0, 0, 3, 45, 49])]}}))
    st = StartRecords(str(tmp_path), [("libero_goal", 0)], demos="0-44").sample(20, np.random.default_rng(0))
    assert {s["index"] for s in st} <= {0, 1, 2} and all(s["env_name"] == "libero_goal:0" and s["task_id"] == 0
                                                          for s in st)
    held = StartRecords(str(tmp_path), [("libero_goal", 0)], demos="45-49").sample(10, np.random.default_rng(0))
    assert {s["demo"] for s in held} <= {45, 49}


def test_reward_probe_moves_and_pairs():
    m = _script("flexpi_reward_probe")
    rng = np.random.default_rng(0)
    ref = np.array([4.0, 0.0, -2.0, -1.0])
    assert np.allclose(m.perturb(ref, "expert", rng), ref)
    assert np.allclose(m.perturb(ref, "turn90", rng), [0.0, 4.0, -2.0, -1.0])
    assert np.allclose(m.perturb(ref, "turn180", rng), [-4.0, 0.0, -2.0, -1.0])
    assert m.perturb(ref, "other_grip", rng)[3] == 1.0
    assert np.linalg.norm(m.perturb(ref * 4, "longer", rng)[:3]) <= 15.0 + 1e-9
    assert m.action_align(ref, ref) == 1.0 and m.action_align(m.perturb(ref, "turn180", rng), ref) < 0.3
    rows = [{"state": "s", "move": "expert", "truth": 1.0, "r": 0.9}, {"state": "s", "move": "turn90", "truth": 5.0,
            "r": 0.5}, {"state": "s", "move": "half", "truth": 2.0, "r": 0.95}, {"state": "t", "move": "expert",
            "truth": 1.0, "r": 0.1}, {"state": "t", "move": "random", "truth": 9.0, "r": 0.2}]
    r = m.pair_accuracy(rows, "r", min_gap=2.0)                 # pairs: (expert, turn90), (half, turn90), (t: expert, random)
    assert r["pairs"] == 3 and abs(r["accuracy"] - 2 / 3) < 1e-9


def test_libero_plus_selection():
    m = _script("libero_plus_tasks")
    bases = {"libero_spatial": ["pick_a", "pick_a_and_b", "pick_c"]}
    cls = {"libero_spatial": [{"id": i + 1, "name": n, "category": c, "difficulty_level": i % 3}
                              for i, (n, c) in enumerate([("pick_a_table_1", "Background Textures"),
                                                          ("pick_a_and_b_light_2", "Light Conditions"),
                                                          ("pick_a_light_3", "Light Conditions"),
                                                          ("pick_c_light_1", "Light Conditions"),
                                                          ("pick_a_view_0_0_100_0_0_initstate_0_noise_3", "Sensor Noise")])]}
    r = m.select(cls, bases, [("libero_spatial", 0), ("libero_spatial", 1)], per=5)
    assert r["tasks"] == ["libero_spatial:0", "libero_spatial:1", "libero_spatial:2"]   # pick_c (task 2): not a base
    assert r["categories"] == {"libero_spatial:0": "plus_background", "libero_spatial:1": "plus_light",
                               "libero_spatial:2": "plus_light"}
    s = _script("libero_eval_summary")
    rows = [{"step": 0, "eval/task/libero_spatial:1/success": 1.0, "eval/task/libero_spatial:2/success": 0.0}]
    assert s.summarize(rows, categories=r["categories"]) == [{"step": 0, "plus_light": 0.5}]


def test_value_head_roundtrip(tmp_path):
    import torch
    m = _script("flexpi_value")
    h = m.ValueHead(dim=24, proj=8, hidden=16)
    f = torch.nn.functional.normalize(torch.randn(3, 5, 24), dim=-1)
    v = h(f)
    assert v.shape == (3,) and bool(((v > 0) & (v < 1)).all())
    torch.save({"config": {"dim": 24, "proj": 8, "hidden": 16}, "state": h.state_dict()}, tmp_path / "v.pt")
    assert torch.allclose(m.load(str(tmp_path / "v.pt"), "cpu")(f), v.detach())


def test_libero_wam_probe_ranks_against_both_truths():
    m = _script("libero_wam_probe")
    assert m.prefer_keys((1.0, -5.0), (0.0, -1.0), (0.5, 1.0)) == 1.0          # success decides first
    assert m.prefer_keys((0.0, -5.0), (0.0, -3.5), (0.5, 1.0)) == 0.0          # then the distance, past its margin
    assert m.prefer_keys((0.0, -5.0), (0.0, -4.5), (0.5, 1.0)) == 0.5
    assert m.prefer_keys((0.0, float("nan")), (0.0, -1.0), (0.5, 1.0)) == 0.5

    def row(move, succ, moves, ref, wam_obj, dp):
        return {"state": "s", "task": "t", "move": move, "truth_success": succ, "truth_neg_moves": -moves,
                "truth_neg_ref_dist": -ref, "psnr_own": 20.0, "psnr_other": 19.0, "hand_err_own": 1.0,
                "hand_err_other": 3.0, "obj_err_own": 1.0, "obj_err_other": 2.0, "obj_moved_real": 0.0,
                "wam/obj": wam_obj, "real/obj": wam_obj, "wam/obj_reach": wam_obj + (-3.0,), "wam/demo_patch": dp, "real/demo_patch": dp,
                "wam/success": 0.1, "wam/value": float("nan"), "action_align": 1.0 if move == "expert" else 0.2}
    rows = [row("expert", 1.0, 4, 0.0, (0.0, -2.0), 0.9), row("turn180", 0.0, float("inf"), 20.0, (0.0, -9.0), 0.5),
            row("half", 1.0, 5, 6.0, (0.0, -4.0), float("nan"))]
    s = m.summarize(rows)
    t = s["rank_vs_success_then_moves"]
    assert t["wam/obj"] == {"accuracy": 1.0, "pairs": 3} and t["action_align"]["accuracy"] == 1.0
    assert t["wam/demo_patch"]["pairs"] == 1 and t["wam/value"]["pairs"] == 0
    assert t["wam/obj_reach"]["accuracy"] == 1.0 and "real/obj_reach" not in t
    assert m.reach_key(0.0, [3.0, 4.0, 0.0], [3.0, 4.0, 2.0]) == (0.0, -2.0, -5.0)
    assert s["truth"]["expert_better"]["success_then_moves"] == {"turn180": 1.0, "half": 1.0}
    assert s["frame_closer_to_own"] == 1.0 and s["hand_closer_to_own"] == 1.0
