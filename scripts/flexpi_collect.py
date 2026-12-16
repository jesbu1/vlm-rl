"""Collect LIBERO episodes with varied commanded moves through a running ``vlmrl.flexpi.server``, recording every
executed action and every 4th step's frames and depth: data for fine-tuning Flex-π into an action-conditioned world
model (``scripts/flexpi_wm_train.py``). An expert's moves are a predictable function of the scene, so a model trained
only on them can ignore its action input; the mix follows the Metaworld WAM's (35% clean, 35% DART noise, 30%
exploratory):

* ``clean``: the demonstration's waypoints (the server's expert), executed by Flex-π's steering;
* ``dart``: the same with Gaussian noise (``--noise`` cm) on every move;
* ``explore``: per move, a random move (5-15 cm, any direction; sometimes a gripper flip), a wrong one (the expert's
  move turned 90-180 degrees about the vertical), or the expert's;
* ``policy``: Flex-π's own chunks (the server's ``policy`` controller), so its own futures are in the data too.

Start states are the training tasks' demonstrations' initial scenes. One ``.npz`` per episode in ``--out``.

``--branch K``: counterfactual branches instead. From a recorded demonstration state (``"t"``: a random step), K copies
each make different moves (the expert's from there, then random, turned and wrong-grip ones; two moves, executed by
``--branch-controller``, the straight-line controller by default: no Flex-π calls). The same observation followed by
different futures is what forces a world model to read its actions: from single trajectories, the future is
predictable from the observation alone.

    python scripts/flexpi_collect.py --url http://localhost:8765 --tasks libero_spatial:0-6 libero_object:0-6 \\
        --episodes 600 --out <dir>
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

KINDS = {"clean": 0.30, "dart": 0.30, "explore": 0.30, "policy": 0.10}


def _move(kind, expert, rng, noise):
    a = np.array(expert, np.float64)
    if kind == "dart":
        a[:3] += rng.normal(0, noise, 3)
    elif kind == "explore":
        u = rng.random()
        if u < 0.4:                                          # a random move
            d = rng.normal(size=3)
            a[:3] = d / np.linalg.norm(d) * rng.uniform(5, 15)
            if rng.random() < 0.1:
                a[3] = -a[3]
        elif u < 0.7:                                        # a wrong move: the expert's, turned about the vertical
            th = rng.uniform(np.pi / 2, np.pi) * rng.choice([-1, 1])
            c, s = np.cos(th), np.sin(th)
            a[:2] = [c * a[0] - s * a[1], s * a[0] + c * a[1]]
    return a


def main():
    from vlmrl.envs.libero import parse_tasks
    from vlmrl.envs.remote import RemoteVecEnv
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://localhost:8765")
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--episodes", type=int, default=600)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max-turns", type=int, default=20)
    p.add_argument("--noise", type=float, default=3.0, help="DART noise (cm)")
    p.add_argument("--demos", type=int, default=50, help="demonstrations per task to start from")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--branch", type=int, default=0, help="counterfactual branches per start state (0: episodes)")
    p.add_argument("--branch-controller", default="straight")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    tasks = parse_tasks(a.tasks)
    env = RemoteVecEnv(a.url, group="collect")             # alongside a trainer's sessions on the same server
    expert = lambda ids: env.client.call("/env/expert", {"ids": list(ids), "session": env.session})["actions"]
    n = len([f for f in os.listdir(a.out) if f.endswith(".npz")])
    if a.branch:
        return branches(a, env, expert, tasks, rng, n)
    while n < a.episodes:
        B = min(a.batch, a.episodes - n)
        kinds = rng.choice(list(KINDS), size=B, p=list(KINDS.values()))
        starts = []
        for k in kinds:
            suite, tid = tasks[rng.integers(len(tasks))]
            starts.append({"suite": suite, "task_id": tid, "demo": int(rng.integers(a.demos)), "record": True,
                           **({"controller": "policy"} if k == "policy" else {})})
        t0 = time.time()
        env.reset(starts)
        active = list(range(B))
        for _ in range(a.max_turns):
            if not active:
                break
            ex = expert(active)
            res = env.step(active, [_move(kinds[i], e, rng, a.noise) for i, e in zip(active, ex)])
            active = [i for i, r in zip(active, res) if not r.terminated]
        traces = env.client.call("/env/trace", {"ids": list(range(B)), "session": env.session})["traces"]
        succ = {k: [] for k in KINDS}
        for k, st, tr in zip(kinds, starts, traces):
            arrays = {key: np.asarray(v) for key, v in tr.items() if key not in ("start", "instruction")}
            np.savez_compressed(os.path.join(a.out, f"ep{n:05d}.npz"), kind=k, suite=st["suite"], task_id=st["task_id"],
                                demo=st["demo"], instruction=tr["instruction"], **arrays)
            succ[k].append(bool(np.any(tr["success"])))
            n += 1
        print(f"{n}/{a.episodes} episodes, {time.time() - t0:.0f}s; success "
              + ", ".join(f"{k} {np.mean(v):.2f} ({len(v)})" for k, v in succ.items() if v), flush=True)


def _branch_move(j: int, e, rng) -> np.ndarray:
    """The j-th branch's first move from the expert's ``e``: the expert's, then random, turned, other-grip ones."""
    a = np.array(e, np.float64)
    kind = ("expert", "random", "turn", "random", "grip", "turn", "random", "random")[j % 8]
    if kind == "random":
        d = rng.normal(size=3)
        a[:3] = d / np.linalg.norm(d) * rng.uniform(4, 15)
    elif kind == "turn":
        th = rng.uniform(np.pi / 3, np.pi) * rng.choice([-1, 1])
        c, s = np.cos(th), np.sin(th)
        a[:2] = [c * a[0] - s * a[1], s * a[0] + c * a[1]]
    elif kind == "grip":
        a[3] = -a[3] if abs(a[3]) > 0 else 1.0
    return a


def branches(a, env, expert, tasks, rng, n):
    """K branches per recorded demonstration state, two moves each; one ``.npz`` per branch."""
    while n < a.episodes:
        S = max(1, min(a.batch, a.episodes - n) // a.branch)
        starts = []
        for _ in range(S):
            suite, tid = tasks[rng.integers(len(tasks))]
            st = {"suite": suite, "task_id": tid, "demo": int(rng.integers(a.demos)), "t": int(rng.integers(5, 160)),
                  "record": True, "controller": a.branch_controller}
            starts += [dict(st) for _ in range(a.branch)]
        t0 = time.time()
        env.reset(starts)
        ids = list(range(len(starts)))
        ex = expert(ids)
        m1 = [_branch_move(j % a.branch, e, rng) for j, e in zip(ids, ex)]
        r1 = env.step(ids, m1)
        m2 = [_branch_move(1, e, rng) for e in expert(ids)]                    # then a random move
        r2 = env.step(ids, m2)
        traces = env.client.call("/env/trace", {"ids": ids, "session": env.session})["traces"]
        for j, (st, tr) in enumerate(zip(starts, traces)):
            arrays = {key: np.asarray(v) for key, v in tr.items() if key not in ("start", "instruction")}
            # the commands (VLM frame: dx, dy, dz cm, grip) and the executed steps after each (cumulative)
            steps = [int((r.info or {}).get("steps", -1)) for r in (r1[j], r2[j])]
            np.savez_compressed(os.path.join(a.out, f"br{n:05d}.npz"), kind="branch", branch=j % a.branch,
                                group=n - j % a.branch, suite=st["suite"], task_id=st["task_id"], demo=st["demo"],
                                t=st["t"], instruction=tr["instruction"], controller=a.branch_controller,
                                moves=np.stack([m1[j], m2[j]]).astype(np.float32), move_steps=np.array(steps),
                                **arrays)
            n += 1
        print(f"{n}/{a.episodes} branches, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
