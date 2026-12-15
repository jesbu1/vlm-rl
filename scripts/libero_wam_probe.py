"""Go / no-go probes for a LIBERO world-action model (``vlmrl/wam``, ``scripts/libero_wam_collect.py``) before RL.

Start states (``--set``): ``train`` / ``heldout``: recorded states of demonstrations (for training tasks the held-out
demonstrations ``--demos``; held-out tasks are zero-shot for the WAM); ``pro``: benchmark start states of LIBERO-PRO's
position swaps, a demonstration retargeted to them. From each, several moves (the waypoint expert's, turned 90° /
180°, half / one and a half its length, random, the other grip), each

* executed by the straight-line controller in the simulator as one full move, as a WAM step is defined, then the
  waypoint expert finishing the task from that outcome (``--finish`` moves at most): the ground truth is **success,
  then fewer moves to success** (independent of every reward's reference); the second truth is the outcome's distance
  (hand + goal objects, cm) to where the expert's own move lands;
* imagined by the WAM (one step, the same start observation).

Measured:

* **sensitivity**: the imagined frame closer (PSNR) to its own move's real frame than to the other moves' (and the
  start frame's PSNR to it, ``psnr_copy``: what repeating the frame gets); the predicted hand / object position
  closer to its own move's real one;
* **rewards**, ranking the moves of each state against both truths (pairs whose truth differs; a tie counts half),
  on the imagined outcome (``wam/``) and the real one (``real/``): ``obj`` (``pref_wam_obj``: success, then the goal
  object's distance to its target, 1 cm margin; no demonstration needed), ``obj_reach`` (then the hand's distance to
  the goal object, 1 cm), ``demo_patch`` (DINOv3 per-patch similarity
  of the agentview to the demonstration's state where the expert's move ends; demonstration starts only), the WAM's
  ``success`` and ``value`` heads, and ``action_align`` (the move against the expert's, no outcome).

    python scripts/libero_wam_probe.py --wam runs/libero_wam/wam.pt --libero-root <LIBERO-PRO> --hdf5-dir <hdf5> \\
        --set heldout --tasks libero_spatial:7-9 libero_object:7-9 --states 8 --out runs/libero_wam/probe_heldout.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MOVES = ("expert", "turn90", "turn180", "half", "longer", "random", "other_grip")


def perturb(e: np.ndarray, kind: str, rng, max_delta: float) -> np.ndarray:
    a = np.array(e, np.float64)
    if kind in ("turn90", "turn180"):
        c, s = (0.0, 1.0) if kind == "turn90" else (-1.0, 0.0)
        a[:2] = [c * a[0] - s * a[1], s * a[0] + c * a[1]]
    elif kind == "half":
        a[:3] *= 0.5
    elif kind == "longer":
        a[:3] *= 1.5
    elif kind == "random":
        d = rng.normal(size=3)
        a[:3] = d / np.linalg.norm(d) * rng.uniform(4.0, max_delta)
    elif kind == "other_grip":
        a[3] = -a[3] if abs(a[3]) > 0 else -1.0
    n = np.linalg.norm(a[:3])
    if n > max_delta:
        a[:3] *= max_delta / n
    return a.astype(np.float32)


def psnr(x, y) -> float:
    return float(10 * np.log10(255.0 ** 2 / max(np.mean((x.astype(np.float32) - y.astype(np.float32)) ** 2), 1e-6)))


def obj_key(success: float, obj, goal) -> tuple:
    """``pref_wam_obj``'s keys of one outcome: success, minus the goal object's distance to its target (cm)."""
    d = np.asarray(goal, float) - np.asarray(obj, float)
    return float(success), (-float(np.linalg.norm(d)) if np.isfinite(d).all() else float("nan"))


def reach_key(success: float, obj, goal) -> tuple:
    """``obj_key``, then minus the hand's distance to the goal object (cm; ``obj`` is relative to the hand): credits
    approaching the object, which one move usually does without moving it."""
    o = np.asarray(obj, float)
    return obj_key(success, obj, goal) + ((-float(np.linalg.norm(o)) if np.isfinite(o).all() else float("nan")),)


def prefer_keys(a, b, margins) -> float:
    """1 if a beats b on the first key that differs by its margin, 0 if b does, 0.5 if no key decides (NaN ties)."""
    for x, y, m in zip(a, b, margins):
        if np.isfinite(x) and np.isfinite(y) and abs(x - y) >= m:
            return 1.0 if x > y else 0.0
    return 0.5


def action_align(a, ref, sigma: float = 2.0, grip_weight: float = 0.25, max_delta: float = 10.0) -> float:
    """``vlmrl.rewards.action_alignment``'s per-turn score."""
    clip = lambda v: v * (max_delta / max(np.linalg.norm(v), max_delta))
    d = float(np.linalg.norm(clip(np.asarray(a[:3])) - clip(np.asarray(ref[:3]))))
    return (1 - grip_weight) * float(np.exp(-0.5 * (d / sigma) ** 2)) + grip_weight * float(np.sign(a[3]) == np.sign(ref[3]))


class Dino:
    """DINOv3 ViT-B/16 (timm; Flex-π's encoder) per-patch features of 224x224 frames, unit length [B, P, D]."""

    def __init__(self, device):
        import timm
        import torch
        self.torch, self.dev = torch, device
        self.m = timm.create_model("vit_base_patch16_dinov3.lvd1689m", pretrained=True).to(device).eval()
        self.prefix = getattr(self.m, "num_prefix_tokens", 5)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def __call__(self, frames):
        t = self.torch
        with t.no_grad():
            x = t.as_tensor(np.stack(frames), device=self.dev).permute(0, 3, 1, 2).float() / 255
            x = t.nn.functional.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
            f = self.m.forward_features((x - self.mean) / self.std)[:, self.prefix:]
            return t.nn.functional.normalize(f.float(), dim=-1)

    def patch_sim(self, frames, ref):
        f, r = self(frames), self([ref])
        return (f * r).sum(-1).mean(-1).cpu().numpy()


def run_task(job):
    """The probe's rows for one task (a worker: its own LIBERO env, WAM and DINOv3)."""
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["MUJOCO_EGL_DEVICE_ID"] = str(job["gpu"])
    import h5py

    from libero_wam_collect import Expert, Recorder, goal_entities, make_env

    from vlmrl.flexpi.libero_sim import (Mover, eef, entity_pos, goal_positions, restore, retarget, settle, snapshot,
                                         waypoints)
    from vlmrl.flexpi.runtime import add_paths
    from vlmrl.flexpi.server import VLM_TO_WORLD, budget
    from vlmrl.wam.adapter import MetaWorldWAM
    a = job["args"]
    add_paths(a["repo"], a["libero_root"])
    suite, tid = job["suite"], job["task_id"]
    rng = np.random.default_rng(job["seed"])
    wam = MetaWorldWAM(a["wam"], sample_steps=a["sample_steps"], seed=job["seed"], max_delta=a["max_delta"])
    dino = Dino("cuda")
    size = wam.vae.cfg.image_size
    env, text, inits, name = make_env(suite, tid, size, job["seed"])
    base = "_".join(suite.split("_")[:2])
    path = os.path.join(a["hdf5_dir"], base, f"{name}_demo.hdf5")
    if not os.path.exists(path):                      # a perturbed suite: the base task's demonstrations
        from libero.libero import benchmark
        path = os.path.join(a["hdf5_dir"], base, f"{benchmark.get_benchmark_dict()[base]().get_task(tid).name}_demo.hdf5")
    lo, _, hi = a["demos"].partition("-")
    with h5py.File(path) as f:
        keys = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))
        keys = keys[int(lo):int(hi) + 1] if a["set"] == "train" else keys
        demos = [(f["data"][k]["states"][:], f["data"][k]["obs/ee_pos"][:], f["data"][k]["actions"][:, 6])
                 for k in keys]
    env.reset()
    obj, target = goal_entities(env)
    rec = Recorder(env, size, obj, target)
    names = [n for n in (obj, target) if n]
    goal_pos = lambda: np.array([entity_pos(env, n) for n in names]).reshape(-1, 3) if names else np.zeros((0, 3))
    absobj = lambda off, st: np.asarray(off, float) + VLM_TO_WORLD.T @ np.asarray(st, float)[:3]   # move frame, cm
    rows = []
    for si in range(a["states"]):
        k = int(rng.integers(len(demos)))
        states, ee, g = demos[k]
        env.reset()
        ref_frame = None
        if a["set"] == "pro":
            o0 = settle(env, env.set_init_state(inits[int(rng.integers(len(inits)))]), 30)
            here, st = goal_positions(env), env.get_sim_state()
            env.set_init_state(states[0])
            there = goal_positions(env)
            o0 = env.set_init_state(st)
            wps, grip0 = retarget(waypoints(ee, g), there, here), -1.0
        else:
            t = int(rng.integers(5, max(6, len(states) - 20)))
            o0 = restore(env, states[t], grip=float(g[t - 1]))
            wps = [(p, q, i) for p, q, i in waypoints(ee, g, index=True) if i > t]
            grip0 = 1.0 if g[t - 1] > 0 else -1.0
            snap = snapshot(env)
            ref_i = wps[0][2] if wps else len(states) - 1
            ro = restore(env, states[ref_i], grip=float(g[ref_i - 1]))
            ref_frame = rec.obs(ro, np.zeros(3), 0).image                 # where the expert's move ends, recorded
            o0 = restore(env, snap)
            wps = [(p, q) for p, q, _ in wps]
        snap = snapshot(env)
        obs0, objs0 = rec.obs(o0, np.zeros(3), 0), goal_pos()
        ref = Expert(wps).move(eef(o0), grip0)
        moves = {kk: perturb(ref, kk, rng, a["max_delta"]) for kk in MOVES}
        real = {}
        for kind, mv in moves.items():
            o = restore(env, snap)
            mover = Mover(env, text, "straight", max_steps=64)
            mover.grip = grip0
            ex = Expert(wps)
            ex.move(eef(o), grip0)                                   # the first query: as when the expert's move was made
            p0 = eef(o)
            gr = None if abs(mv[3]) < 1e-6 else (1.0 if mv[3] < 0 else -1.0)
            r = mover.move(o, p0 + VLM_TO_WORLD @ mv[:3] / 100.0, gr)
            out = rec.obs(r.obs, VLM_TO_WORLD.T @ (eef(r.obs) - p0) * 100.0, r.steps)
            hand1, objs1 = eef(r.obs), goal_pos()
            o, steps, n_moves, done = r.obs, r.steps, 1, bool(mover.success)
            move_done = done
            while not done and n_moves < a["finish"] + 1 and steps < budget(suite):   # the expert finishes the task
                e = ex.move(eef(o), mover.grip)
                gr = None if abs(e[3]) < 1e-6 else (1.0 if e[3] < 0 else -1.0)
                r = mover.move(o, eef(o) + VLM_TO_WORLD @ np.clip(e[:3], -a["max_delta"], a["max_delta"]) / 100.0, gr)
                o, steps, n_moves, done = r.obs, steps + r.steps, n_moves + 1, bool(mover.success)
            real[kind] = {"obs": out, "success": done, "moves": n_moves if done else np.inf, "hand": hand1, "objs": objs1,
                          "move_success": move_done}
        hand_e, objs_e = real["expert"]["hand"], real["expert"]["objs"]
        start = {"image": obs0.image, "state": obs0.state, "object_offset": obs0.extras["object_offset"],
                 "goal_offset": obs0.extras["goal_offset"], "instruction": text, "env_name": f"{suite}:{tid}"}
        ids = wam.init([start] * len(moves))
        _, frames, wx = wam.step(ids, np.stack(list(moves.values())))
        dp_real = dp_wam = [np.nan] * len(moves)
        if ref_frame is not None:
            dp_real = dino.patch_sim([real[kk]["obs"].image for kk in moves], ref_frame)
            dp_wam = dino.patch_sim(frames, ref_frame)
        for j, kind in enumerate(moves):
            rr = real[kind]
            others = [kk for kk in moves if kk != kind]
            ro = rr["obs"]
            g_w = wx["goal_offset"][j] if wx["goal_offset"][j] is not None else np.full(3, np.nan)
            rows.append({
                "state": f"{suite}:{tid}#{si}", "task": f"{suite}:{tid}", "move": kind,
                "truth_success": float(rr["success"]), "truth_neg_moves": -float(rr["moves"]),
                "truth_neg_ref_dist": -100.0 * float(np.linalg.norm(rr["hand"] - hand_e)
                                                     + np.linalg.norm(rr["objs"] - objs_e, axis=-1).sum()),
                "psnr_own": psnr(frames[j], ro.image), "psnr_copy": psnr(obs0.image, ro.image),
                "psnr_other": float(np.mean([psnr(frames[j], real[kk]["obs"].image) for kk in others])),
                "hand_err_own": float(np.linalg.norm(wx["state"][j][:3] - ro.state[:3])),
                "hand_err_other": float(np.mean([np.linalg.norm(wx["state"][j][:3] - real[kk]["obs"].state[:3])
                                                 for kk in others])),
                "obj_err_own": float(np.linalg.norm(wx["object_offset"][j] - ro.extras["object_offset"])),
                "obj_err_other": float(np.mean([np.linalg.norm(wx["object_offset"][j] - real[kk]["obs"].extras["object_offset"])
                                                for kk in others])),
                "objabs_err_own": float(np.linalg.norm(absobj(wx["object_offset"][j], wx["state"][j])
                                                       - absobj(ro.extras["object_offset"], ro.state))),
                "objabs_err_other": float(np.mean([np.linalg.norm(absobj(wx["object_offset"][j], wx["state"][j])
                                                                  - absobj(real[kk]["obs"].extras["object_offset"],
                                                                           real[kk]["obs"].state)) for kk in others])),
                "obj_moved_real": 100.0 * float(np.linalg.norm(rr["objs"][0] - objs0[0])) if len(objs0) else 0.0,
                "wam/obj": obj_key(float(wx["success_prob"][j] >= 0.5), wx["object_offset"][j], g_w),
                "real/obj": obj_key(float(rr["move_success"]), ro.extras["object_offset"], ro.extras["goal_offset"]),
                "wam/obj_reach": reach_key(float(wx["success_prob"][j] >= 0.5), wx["object_offset"][j], g_w),
                "real/obj_reach": reach_key(float(rr["move_success"]), ro.extras["object_offset"],
                                            ro.extras["goal_offset"]),
                "raw": {"wam_obj": np.asarray(wx["object_offset"][j], float).tolist(),      # for rescoring
                        "wam_goal": np.asarray(g_w, float).tolist(), "wam_hand": np.asarray(wx["state"][j], float).tolist(),
                        "real_obj": np.asarray(ro.extras["object_offset"], float).tolist(),
                        "real_goal": np.asarray(ro.extras["goal_offset"], float).tolist(),
                        "real_hand": np.asarray(ro.state, float).tolist(), "move": moves[kind].tolist()},
                "wam/demo_patch": float(dp_wam[j]), "real/demo_patch": float(dp_real[j]),
                "wam/success": float(wx["success_prob"][j]),
                "wam/value": float(wx["value"][j]) if "value" in wx else float("nan"),
                "action_align": action_align(moves[kind], ref)})
    env.close()
    return rows


REWARDS = {"wam/obj": (1.0, 1.0), "real/obj": (1.0, 1.0), "wam/obj_reach": (1.0, 1.0, 1.0),
           "real/obj_reach": (1.0, 1.0, 1.0), "wam/demo_patch": (0.0,), "real/demo_patch": (0.0,),
           "wam/success": (0.0,), "wam/value": (0.0,), "action_align": (0.0,)}
TRUTHS = {"success_then_moves": (("truth_success", "truth_neg_moves"), (0.5, 1.0)),
          "reference_distance": (("truth_neg_ref_dist",), (2.0,))}


def summarize(rows: list[dict]) -> dict:
    """The probe's numbers from its rows (see the module docstring)."""
    m = lambda k, rs=rows: float(np.mean([r[k] for r in rs]))
    out = {"psnr_own": m("psnr_own"), "psnr_other": m("psnr_other"),
           **({"psnr_copy": m("psnr_copy")} if "psnr_copy" in rows[0] else {}),
           "frame_closer_to_own": float(np.mean([r["psnr_own"] > r["psnr_other"] for r in rows])),
           "hand_err_own_cm": m("hand_err_own"), "hand_err_other_cm": m("hand_err_other"),
           "hand_closer_to_own": float(np.mean([r["hand_err_own"] < r["hand_err_other"] for r in rows])),
           "obj_err_own_cm": m("obj_err_own"), "obj_err_other_cm": m("obj_err_other")}
    moved = [r for r in rows if r["obj_moved_real"] > 1.0]
    if moved:                                         # the moves that really moved the goal object
        out["moved_object"] = {"moves": len(moved), "obj_err_own_cm": m("obj_err_own", moved),
                               "obj_closer_to_own": float(np.mean([r["obj_err_own"] < r["obj_err_other"]
                                                                   for r in moved])),
                               "obj_position_err_own_cm": m("objabs_err_own", moved),
                               "obj_position_err_other_cm": m("objabs_err_other", moved),
                               "obj_position_closer_to_own": float(np.mean([r["objabs_err_own"] < r["objabs_err_other"]
                                                                            for r in moved]))}
    by: dict = {}
    for r in rows:
        by.setdefault(r["state"], {})[r["move"]] = r
    key = lambda r, name: tuple(r[name]) if isinstance(r[name], (list, tuple)) else (r[name],)
    out["truth"] = {"success_after_finish": m("truth_success"),
                    "expert_better": {}}
    for tname, (tkeys, tm) in TRUTHS.items():
        tk = lambda r: tuple(r[k] for k in tkeys)
        res = {}
        for rname, rm in REWARDS.items():
            if rname not in rows[0]:
                continue                              # rows of an older probe
            hits = []
            for mv in by.values():
                ks = list(mv)
                for i, x in enumerate(ks):
                    for y in ks[i + 1:]:
                        t = prefer_keys(tk(mv[x]), tk(mv[y]), tm)
                        if t == 0.5:
                            continue
                        if not (np.isfinite(key(mv[x], rname)).any() and np.isfinite(key(mv[y], rname)).any()):
                            continue                  # the reward is not defined here (no reference frame, no head)
                        w = prefer_keys(key(mv[x], rname), key(mv[y], rname), rm)
                        hits.append(1.0 if w == t else 0.5 if w == 0.5 else 0.0)
            res[rname] = {"accuracy": round(float(np.mean(hits)), 3) if hits else None, "pairs": len(hits)}
        out[f"rank_vs_{tname}"] = res
        wins = {kk: [] for kk in MOVES[1:]}
        for mv in by.values():
            for kk in wins:
                if "expert" in mv and kk in mv:
                    wins[kk].append(prefer_keys(tk(mv["expert"]), tk(mv[kk]), tm))
        out["truth"]["expert_better"][tname] = {kk: round(float(np.mean(v)), 3) for kk, v in wins.items() if v}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wam", required=True)
    p.add_argument("--repo", default=os.path.expanduser("~/projects/flexpi_dev/flex-pi"))
    p.add_argument("--libero-root", required=True)
    p.add_argument("--hdf5-dir", required=True)
    p.add_argument("--set", choices=["train", "heldout", "pro"], required=True)
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--states", type=int, default=6, help="start states per task")
    p.add_argument("--demos", default="45-49", help="train: demonstrations to start from (held out of the WAM data)")
    p.add_argument("--finish", type=int, default=15, help="expert moves to finish the task after the probed move")
    p.add_argument("--max-delta", type=float, default=15.0)
    p.add_argument("--sample-steps", type=int, default=20)
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from vlmrl.envs.libero import parse_tasks
    gpus = [int(g) for g in a.gpus.split(",")]
    jobs = [{"suite": s, "task_id": t, "seed": a.seed * 1009 + i, "gpu": gpus[i % len(gpus)], "args": vars(a)}
            for i, (s, t) in enumerate(parse_tasks(a.tasks))]
    t0, rows = time.time(), []
    with mp.get_context("spawn").Pool(min(a.workers, len(jobs))) as pool:
        for r in pool.imap_unordered(run_task, jobs):
            rows += r
            print(f"{r[0]['task'] if r else '?'}: {len(rows)} moves, {time.time() - t0:.0f}s", flush=True)
    res = summarize(rows)
    res.update(set=a.set, tasks=a.tasks, wam=a.wam, states=len({r["state"] for r in rows}), moves=len(rows))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    json.dump(rows, open(a.out.replace(".json", "_rows.json"), "w"))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
