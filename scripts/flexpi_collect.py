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
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    tasks = parse_tasks(a.tasks)
    env = RemoteVecEnv(a.url, group="collect")             # alongside a trainer's sessions on the same server
    expert = lambda ids: env.client.call("/env/expert", {"ids": list(ids), "session": env.session})["actions"]
    n = len([f for f in os.listdir(a.out) if f.endswith(".npz")])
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


if __name__ == "__main__":
    main()
