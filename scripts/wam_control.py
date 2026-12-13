"""Does steering the WAM through its flows work, in the real simulator? (``vlmrl/wam/control.py``)

    python scripts/wam_control.py inverse runs/wam/ml10/wam.pt --out runs/wam_control   # target hand position -> move
    python scripts/wam_control.py project runs/wam/ml10/wam.pt --out runs/wam_control   # commanded move -> data-like move

``inverse``: from resets of ML10's training-task variations, a target hand position (a random offset of 3–9 cm, or toward
the task object, at most 9 cm), reached in one move by (a) the straight move to it, (b) the move found by inverting the
WAM's world-model flow. Executed in the simulator from the same reset; reports where the hand ends up (cm from the
target), real and as the WAM predicts it.

``project``: closed-loop episodes in the simulator (ML10 training and held-out tasks) where every move is a command
from a source, projected onto the WAM policy's moves at that state with a strength (0 = the command, SDEdit 1 = the
WAM's own policy). Sources: ``noisy_expert`` (the scripted expert + 3 cm noise, a random move 25% of the time) and
``straight`` (a generic straight-line intent: open, go to the object, close, carry it to the goal). Reports success.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _env(**kw):
    from vlmrl.envs.metaworld import MetaWorldVecEnv
    return MetaWorldVecEnv("ML10", seed=0, action_frame="camera", **kw)


def _starts(split: str, per_task: int, tasks=None):
    from vlmrl.wam.data import benchmark_variations
    by = {}
    for s, _ in benchmark_variations("ML10", split, tasks):
        by.setdefault(s["env_name"], []).append(s)
    return [dict(vs[i % len(vs)], seed=i) for _, vs in sorted(by.items()) for i in range(per_task)]


def run_inverse(wam, a) -> dict:
    from vlmrl.wam.adapter import start_states_from_env
    from vlmrl.wam.control import inverse_dynamics, predict_next_state
    import torch
    env = _env()
    rng = np.random.default_rng(a.seed)
    starts = _starts("train", a.per_task)
    out = {}
    try:
        filled = start_states_from_env(env, starts)
        hand = np.stack([np.asarray(f["state"][:3], np.float64) for f in filled])
        R = wam.R
        for kind in ("random", "object"):
            if kind == "random":
                d = rng.normal(size=(len(starts), 3))
                d *= (rng.uniform(3, 9, len(starts)) / np.linalg.norm(d, axis=1))[:, None]
            else:
                d = np.stack([R @ np.asarray(f["object_offset"], np.float64) for f in filled])
                n = np.linalg.norm(d, axis=1, keepdims=True)
                d *= np.minimum(1.0, 9.0 / np.maximum(n, 1e-6))
            target = hand + d
            t0 = time.time()
            states = wam.init(filled)
            inv, pred_inv, straight = inverse_dynamics(wam, states, target, iters=a.iters, lr=a.lr, steps=a.steps)
            with torch.no_grad():
                a_n = (torch.as_tensor(straight, device=wam.dev) - wam.a_mean) / wam.a_std
                pred_straight = predict_next_state(wam, states, a_n, a.steps)[:, :3].cpu().numpy()
            res = {}
            for name, moves, pred in (("straight", straight, pred_straight), ("wam_inverse", inv, pred_inv)):
                env.reset(starts)
                obs = [r.obs for r in env.step(list(range(len(starts))), list(moves))]
                real = np.stack([np.asarray(o.state[:3], np.float64) for o in obs])
                err = np.linalg.norm(real - target, axis=1)
                perr = np.linalg.norm(pred - target, axis=1)
                gap = np.linalg.norm(pred - real, axis=1)
                res[name] = {"real_err_cm_mean": float(err.mean()), "real_err_cm_median": float(np.median(err)),
                             "within_1cm": float((err < 1).mean()), "within_2cm": float((err < 2).mean()),
                             "predicted_err_cm_mean": float(perr.mean()), "wam_vs_real_cm_mean": float(gap.mean()),
                             "move_len_cm": float(np.linalg.norm(moves[:, :3], axis=1).mean())}
            res["moves_differ_cm"] = float(np.linalg.norm(inv[:, :3] - straight[:, :3], axis=1).mean())
            res["seconds"] = round(time.time() - t0, 1)
            out[kind] = res
            print(kind, json.dumps(res), flush=True)
    finally:
        env.close()
    return out


def straight_intent(obs_list, grasped: list[bool]) -> np.ndarray:
    """A generic command with no per-task logic: open and go to the task object; within 2 cm close the gripper; then
    carry it toward the goal. Uses the env's object / goal offsets (camera frame). Updates ``grasped`` in place."""
    out = []
    for k, o in enumerate(obs_list):
        ex = o.extras or {}
        obj = np.asarray(ex.get("object_offset", [0, 0, 0]), float)
        g = ex.get("goal_offset")
        if not grasped[k] and np.linalg.norm(obj) > 2.0:
            out.append(np.r_[obj, 1.0])
        elif not grasped[k]:
            grasped[k] = True
            out.append(np.r_[0.0, 0.0, 0.0, -1.0])
        else:
            out.append(np.r_[np.asarray(g, float) if g is not None else np.zeros(3), -1.0])
    return np.stack(out).astype(np.float32)


def run_project(wam, a) -> dict:
    from vlmrl.envs.metaworld import oracle_action
    from vlmrl.wam.adapter import start_states_from_env
    from vlmrl.wam.control import project
    rng = np.random.default_rng(a.seed)
    configs = [(src, s, "sdedit") for src in a.sources.split(",") for s in [float(x) for x in a.strengths.split(",")]]
    configs += [(src, s, "invert") for src in a.sources.split(",") for s in [float(x) for x in a.invert.split(",") if x]]
    if a.goal:
        configs = [(src, 0.0, "sdedit") for src in a.sources.split(",")] + [(src, 1.0, "goal") for src in a.sources.split(",")]
    env = _env()
    out = {}
    try:
        for split in a.splits.split(","):
            starts = _starts(split, a.per_task)
            for src, strength, mode in configs:
                key = f"{split}/{src}/{mode}/{strength:g}"
                t0 = time.time()
                filled = start_states_from_env(env, starts)
                states = wam.init(filled)
                obs = env.reset(starts)
                grasped = [False] * len(starts)
                active, ok = list(range(len(starts))), np.zeros(len(starts), bool)
                by_task = {}
                for t in range(15):
                    if not active:
                        break
                    if src == "noisy_expert":
                        cmd = np.stack([oracle_action(env, k) for k in active]).astype(np.float32)
                        cmd[:, :3] += rng.normal(0, 3.0, (len(active), 3))
                        rand = rng.random(len(active)) < 0.25
                        cmd[rand, :3] = rng.normal(size=(rand.sum(), 3)) * 5
                    else:
                        flags = [grasped[k] for k in active]
                        cmd = straight_intent([obs[k] for k in active], flags)
                        for k, f in zip(active, flags):
                            grasped[k] = f
                    if mode == "goal":           # the command as a target for a target-conditioned WAM
                        moves = wam.goal_action([states[k] for k in active], cmd, a.proj_steps,
                                                unconditional=a.unconditional)
                    else:
                        moves = project(wam, [states[k] for k in active], cmd, strength, mode, a.proj_steps,
                                        unconditional=a.unconditional)
                    results = env.step(active, list(moves))
                    new = wam.observe([states[k] for k in active], moves, [r.obs for r in results])
                    still = []
                    for j, (k, r) in enumerate(zip(active, results)):
                        states[k], obs[k] = new[j], r.obs
                        if r.info.get("success"):
                            ok[k] = True
                        elif not (r.terminated or r.truncated):
                            still.append(k)
                    active = still
                for s, good in zip(starts, ok):
                    by_task.setdefault(s["env_name"].removesuffix("-v3"), []).append(good)
                out[key] = {"success": float(ok.mean()), "per_task": {k: float(np.mean(v)) for k, v in sorted(by_task.items())},
                            "seconds": round(time.time() - t0, 1)}
                print(key, json.dumps(out[key]), flush=True)
                with open(os.path.join(a.out, "project.json"), "w") as f:
                    json.dump(out, f, indent=1)
    finally:
        env.close()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["inverse", "project", "both"])
    ap.add_argument("checkpoint")
    ap.add_argument("--out", default="runs/wam_control")
    ap.add_argument("--per_task", type=int, default=20, help="episodes (resets) per task")
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=5, help="DDIM steps of the world model inside the inversion")
    ap.add_argument("--sources", default="noisy_expert,straight")
    ap.add_argument("--strengths", default="0,0.3,0.5,0.7,1")
    ap.add_argument("--invert", default="0.5,1", help="strengths for the deterministic-inversion variant")
    ap.add_argument("--proj_steps", type=int, default=10)
    ap.add_argument("--unconditional", action="store_true", help="project onto the policy without the instruction")
    ap.add_argument("--splits", default="train,test")
    ap.add_argument("--goal", action="store_true", help="the raw command vs the command as a target (target_dim WAM)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from vlmrl.remote import local_copy
    from vlmrl.wam.adapter import MetaWorldWAM
    os.makedirs(a.out, exist_ok=True)
    wam = MetaWorldWAM(local_copy(a.checkpoint), sample_steps=10, policy_steps=10, seed=a.seed)
    if a.what in ("inverse", "both"):
        with open(os.path.join(a.out, "inverse.json"), "w") as f:
            json.dump(run_inverse(wam, a), f, indent=1)
    if a.what in ("project", "both"):
        run_project(wam, a)


if __name__ == "__main__":
    main()
