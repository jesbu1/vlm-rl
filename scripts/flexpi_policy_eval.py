"""Flex-π's own policy on a LIBERO evaluation set, through ``vlmrl.flexpi.server``: the reference for the VLM policies,
on the same start states as the trainer's evaluation (``env=libero``'s balanced eval sampler, the trainer's seed).
Each episode is Flex-π's chunks (start states with ``"controller": "policy"``; the server replans every ``--replan``
steps) until success or the suite's step budget; each turn asks for a far move, which the policy ignores. Writes one
line in the trainer's metrics format (``eval/success``, ``eval/task/<task>/success``) for
``scripts/libero_eval_summary.py``.

    python scripts/flexpi_policy_eval.py --url http://localhost:8765 --tasks libero_spatial:0-9 libero_object:0-9 \\
        --episodes 192 --out runs/flexpi_policy/metrics.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://localhost:8765")
    p.add_argument("--tasks", nargs="+", required=True, help="the eval tasks (as env_kwargs.eval_tasks)")
    p.add_argument("--episodes", type=int, default=96)
    p.add_argument("--seed", type=int, default=0, help="the trainer's seed (its eval starts: rng 10000 + seed)")
    p.add_argument("--group", default="default", help="the server's client group (the default ends a trainer's slots)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from vlmrl.envs.libero import make_libero
    from vlmrl.envs.remote import RemoteVecEnv
    b = make_libero(url=a.url, train_tasks=a.tasks[:1], eval_tasks=a.tasks, eval_split="test")
    starts = [{**s, "controller": "policy"} for s in b.eval_sampler.sample(a.episodes, np.random.default_rng(10_000 + a.seed))]
    env = RemoteVecEnv(a.url, group=a.group)
    t0 = time.time()
    env.reset(starts)
    live, success, turns = list(range(len(starts))), np.zeros(len(starts), bool), 0
    while live:
        res = env.step(live, [np.array([0.0, 0.0, 15.0, 0.0])] * len(live))
        turns += 1
        nxt = []
        for k, r in zip(live, res):
            success[k] |= bool(r.info.get("success", r.reward > 0))
            if not r.terminated:
                nxt.append(k)
        live = nxt
    per = defaultdict(list)
    for s, ok in zip(starts, success):
        per[s["env_name"]].append(float(ok))
    row = {"step": 0, "eval/success": float(success.mean()), "time/eval": round(time.time() - t0, 1),
           **{f"eval/task/{t}/success": float(np.mean(v)) for t, v in sorted(per.items())}}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"Flex-π policy: success {row['eval/success']:.3f} over {len(starts)} episodes, {row['time/eval']}s")


if __name__ == "__main__":
    main()
