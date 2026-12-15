"""Go / no-go probes for a LIBERO world-action model (``vlmrl/wam``, ``scripts/libero_wam_collect.py``) before RL.

From LIBERO states (``--set train``: held-out demonstrations' recorded states of training tasks; ``heldout`` /
``pro``: benchmark start states of held-out tasks or LIBERO-PRO's position swaps, zero-shot), several moves (the
waypoint expert's, turned 90° / 180°, half / one and a half its length, random, the other grip), each executed by
the straight-line controller in the simulator (the ground truth) and imagined by the WAM (one step, the same start
observation):

* **sensitivity**: is the imagined frame closer (PSNR) to its own move's real frame than to the other moves'? Is the
  predicted hand / object position closer to its own move's real one?
* **frame PSNR** of the imagined frame against the simulator's;
* **one-step reward**: pairs of moves from the same state ranked by the WAM's own outcome as ``pref_wam_obj`` ranks
  them (the success head, then the goal object's predicted distance to its target, 1 cm margin) against the same
  ranking from the simulator's true outcome; and how often the expert's move beats each perturbation.

    python scripts/libero_wam_probe.py --wam runs/libero_wam/wam.pt --libero-root <LIBERO-PRO> --hdf5-dir <hdf5> \\
        --set heldout --tasks libero_spatial:7-9 libero_object:7-9 --states 8 --out runs/libero_wam/probe_heldout.json
"""
from __future__ import annotations

import argparse
import json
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


def outcome_key(success: float, obj, goal):
    """``pref_wam_obj``'s keys of one outcome: success, minus the object's distance to its target (cm)."""
    d = np.asarray(goal, float) - np.asarray(obj, float)
    return float(success), (-float(np.linalg.norm(d)) if np.isfinite(d).all() else float("nan"))


def prefer(a, b, margin: float = 1.0) -> float:
    """1 if outcome a beats b (success first, then the distance with a margin), 0 if b beats a, 0.5 for a tie."""
    if a[0] != b[0]:
        return 1.0 if a[0] > b[0] else 0.0
    if np.isfinite(a[1]) and np.isfinite(b[1]) and abs(a[1] - b[1]) >= margin:
        return 1.0 if a[1] > b[1] else 0.0
    return 0.5


def starts_of(a, env, suite, tid, demos, inits, rng, n):
    """(start observation, the expert's waypoints) pairs: held-out demonstrations' states (train) or benchmark start
    states with a demonstration retargeted to them (heldout / pro)."""
    from vlmrl.flexpi.libero_sim import goal_positions, restore, retarget, settle, snapshot, waypoints
    out = []
    for _ in range(n):
        k = int(rng.integers(len(demos)))
        states, ee, g = demos[k]
        env.reset()
        if a.set == "train":
            t = int(rng.integers(5, max(6, len(states) - 20)))
            o = restore(env, states[t], grip=float(g[t - 1]))
            wps = [(p, q) for p, q, i in waypoints(ee, g, index=True) if i > t]
            grip = 1.0 if g[t - 1] > 0 else -1.0
        else:
            o = settle(env, env.set_init_state(inits[int(rng.integers(len(inits)))]), 30)
            here, st = goal_positions(env), env.get_sim_state()
            env.set_init_state(states[0])
            there = goal_positions(env)
            o = env.set_init_state(st)
            wps, grip = retarget(waypoints(ee, g), there, here), -1.0
        out.append((snapshot(env), o, wps, grip))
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
    p.add_argument("--max-delta", type=float, default=15.0)
    p.add_argument("--sample-steps", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    import h5py

    from libero_wam_collect import Expert, Recorder, goal_entities, make_env

    from vlmrl.envs.libero import parse_tasks
    from vlmrl.flexpi.libero_sim import Mover, eef, restore
    from vlmrl.flexpi.runtime import add_paths
    from vlmrl.flexpi.server import VLM_TO_WORLD
    from vlmrl.wam.adapter import MetaWorldWAM
    add_paths(a.repo, a.libero_root)
    wam = MetaWorldWAM(a.wam, sample_steps=a.sample_steps, seed=a.seed, max_delta=a.max_delta)
    rng = np.random.default_rng(a.seed)
    lo, _, hi = a.demos.partition("-")
    rows, t0 = [], time.time()
    for suite, tid in parse_tasks(a.tasks):
        env, text, inits, name = make_env(suite, tid, wam.vae.cfg.image_size, a.seed)
        base = "_".join(suite.split("_")[:2])
        path = os.path.join(a.hdf5_dir, base, f"{name}_demo.hdf5")
        if not os.path.exists(path):                      # a perturbed suite: the base task's demonstrations
            from libero.libero import benchmark
            path = os.path.join(a.hdf5_dir, base, f"{benchmark.get_benchmark_dict()[base]().get_task(tid).name}_demo.hdf5")
        with h5py.File(path) as f:
            keys = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))
            keys = keys[int(lo):int(hi) + 1] if a.set == "train" else keys
            demos = [(f["data"][k]["states"][:], f["data"][k]["obs/ee_pos"][:], f["data"][k]["actions"][:, 6])
                     for k in keys]
        env.reset()
        rec = Recorder(env, wam.vae.cfg.image_size, *goal_entities(env))
        for si, (snap, o0, wps, grip0) in enumerate(starts_of(a, env, suite, tid, demos, inits, rng, a.states)):
            obs0 = rec.obs(o0, np.zeros(3), 0)
            ref = Expert(wps).move(eef(o0), grip0)
            moves = {k: perturb(ref, k, rng, a.max_delta) for k in MOVES}
            real = {}
            for kind, mv in moves.items():                          # the simulator: the same start, each move
                o = restore(env, snap)
                mover = Mover(env, text, "straight", max_steps=64)
                mover.grip = grip0
                p0 = eef(o)
                g = None if abs(mv[3]) < 1e-6 else (1.0 if mv[3] < 0 else -1.0)
                r = mover.move(o, p0 + VLM_TO_WORLD @ mv[:3] / 100.0, g)
                real[kind] = (rec.obs(r.obs, VLM_TO_WORLD.T @ (eef(r.obs) - p0) * 100.0, r.steps), bool(mover.success))
            start = {"image": obs0.image, "state": obs0.state, "object_offset": obs0.extras["object_offset"],
                     "goal_offset": obs0.extras["goal_offset"], "instruction": text, "env_name": f"{suite}:{tid}"}
            ids = wam.init([start] * len(moves))
            _, frames, ex = wam.step(ids, np.stack(list(moves.values())))
            for j, kind in enumerate(moves):
                ro, rs = real[kind]
                others = [k for k in moves if k != kind]
                hand_w, hand_r = ex["state"][j][:3], ro.state[:3]
                rows.append({
                    "state": f"{suite}:{tid}#{si}", "move": kind,
                    "psnr_own": psnr(frames[j], ro.image),
                    "psnr_other": float(np.mean([psnr(frames[j], real[k][0].image) for k in others])),
                    "hand_err_own": float(np.linalg.norm(hand_w - hand_r)),
                    "hand_err_other": float(np.mean([np.linalg.norm(hand_w - real[k][0].state[:3]) for k in others])),
                    "obj_err_own": float(np.linalg.norm(ex["object_offset"][j] - ro.extras["object_offset"])),
                    "obj_err_other": float(np.mean([np.linalg.norm(ex["object_offset"][j] - real[k][0].extras["object_offset"])
                                                    for k in others])),
                    "obj_moved_real": float(np.linalg.norm((ro.extras["object_offset"] + ro.state[:3])
                                                           - (obs0.extras["object_offset"] + obs0.state[:3]))),
                    "wam_key": outcome_key(float(ex["success_prob"][j] >= 0.5), ex["object_offset"][j],
                                           ex["goal_offset"][j] if ex["goal_offset"][j] is not None else [np.nan] * 3),
                    "real_key": outcome_key(float(rs), ro.extras["object_offset"], ro.extras["goal_offset"]),
                    "success_prob": float(ex["success_prob"][j]), "real_success": rs})
        env.close()
        print(f"{suite}:{tid}: {len(rows)} moves, {time.time() - t0:.0f}s", flush=True)
    res = summarize(rows)
    res.update(set=a.set, tasks=a.tasks, wam=a.wam, states=len({r["state"] for r in rows}), moves=len(rows))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    json.dump(rows, open(a.out.replace(".json", "_rows.json"), "w"))
    print(json.dumps(res, indent=1))


def summarize(rows: list[dict]) -> dict:
    """The probe's numbers from its rows (see the module docstring)."""
    m = lambda k: float(np.mean([r[k] for r in rows]))
    out = {"psnr_own": m("psnr_own"), "psnr_other": m("psnr_other"),
           "frame_closer_to_own": float(np.mean([r["psnr_own"] > r["psnr_other"] for r in rows])),
           "hand_err_own_cm": m("hand_err_own"), "hand_err_other_cm": m("hand_err_other"),
           "hand_closer_to_own": float(np.mean([r["hand_err_own"] < r["hand_err_other"] for r in rows])),
           "obj_err_own_cm": m("obj_err_own"), "obj_err_other_cm": m("obj_err_other")}
    moved = [r for r in rows if r["obj_moved_real"] > 1.0]
    if moved:                                         # the moves that really moved the object
        out["moved_object"] = {"moves": len(moved), "obj_err_own_cm": float(np.mean([r["obj_err_own"] for r in moved])),
                               "obj_closer_to_own": float(np.mean([r["obj_err_own"] < r["obj_err_other"]
                                                                   for r in moved]))}
    by: dict = {}
    for r in rows:
        by.setdefault(r["state"], {})[r["move"]] = r
    hits, wins = [], {k: [] for k in MOVES[1:]}
    for mv in by.values():
        ks = list(mv)
        for i, x in enumerate(ks):
            for y in ks[i + 1:]:
                t = prefer(tuple(mv[x]["real_key"]), tuple(mv[y]["real_key"]))
                if t == 0.5:
                    continue                          # the simulator cannot tell them apart
                w = prefer(tuple(mv[x]["wam_key"]), tuple(mv[y]["wam_key"]))
                hits.append(1.0 if w == t else 0.5 if w == 0.5 else 0.0)
        if "expert" in mv:
            for k in wins:
                if k in mv:
                    wins[k].append(prefer(tuple(mv["expert"]["wam_key"]), tuple(mv[k]["wam_key"])))
    out["reward_pairs"] = len(hits)
    out["reward_accuracy"] = float(np.mean(hits)) if hits else float("nan")
    out["expert_wins_wam"] = {k: round(float(np.mean(v)), 3) for k, v in wins.items() if v}
    real_wins = {k: [] for k in MOVES[1:]}
    for mv in by.values():
        for k in real_wins:
            if "expert" in mv and k in mv:
                real_wins[k].append(prefer(tuple(mv["expert"]["real_key"]), tuple(mv[k]["real_key"])))
    out["expert_wins_real"] = {k: round(float(np.mean(v)), 3) for k, v in real_wins.items() if v}
    return out


if __name__ == "__main__":
    main()
