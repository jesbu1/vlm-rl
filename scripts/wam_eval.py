"""Evaluate a WAM checkpoint (``vlmrl/wam/eval.py``); results are written as JSON.

    # as a policy, closed loop in the real simulator (needs metaworld)
    python scripts/wam_eval.py policy runs/wam/mt10/wam.pt --bench MT10 --split train --episodes 50
    # as a world model: open-loop frame prediction on held-out episodes + PNG strips (real vs imagined)
    python scripts/wam_eval.py frames runs/wam/ml10/wam.pt --data 'data/wam/eval/ML10_train_*.npz' --strips 6
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    from vlmrl.wam.adapter import MetaWorldWAM
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["policy", "frames"])
    ap.add_argument("ckpt", help="WAM checkpoint; policy: 'expert' runs the scripted expert on the same episodes")
    ap.add_argument("--bench", default="MT10")
    ap.add_argument("--split", default="train")
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--episodes", type=int, default=50, help="policy: episodes per task")
    ap.add_argument("--data", default=None, help="frames: episode shards (glob, comma-separated)")
    ap.add_argument("--max_windows", type=int, default=4000)
    ap.add_argument("--strips", type=int, default=4, help="frames: episodes drawn as PNG strips")
    ap.add_argument("--steps", type=int, default=20, help="DDIM steps (world and policy)")
    ap.add_argument("--out", default=None, help="JSON path (default: next to the checkpoint)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    expert = args.ckpt == "expert"
    wam = None if expert else MetaWorldWAM(args.ckpt, device=args.device, sample_steps=args.steps,
                                           policy_steps=args.steps, seed=args.seed)
    base = os.getcwd() if expert else os.path.dirname(os.path.abspath(args.ckpt))
    if args.what == "policy":
        from vlmrl.wam.data import resolve_tasks
        from vlmrl.wam.eval import closed_loop
        tasks = resolve_tasks(args.tasks) if args.tasks else None
        res = closed_loop(wam, args.bench, args.split, tasks, args.episodes)
        out = args.out or os.path.join(base, f"{'expert' if expert else 'policy'}_{args.bench}_{args.split}.json")
    else:
        import numpy as np

        from vlmrl.wam.data import EpisodeData
        from vlmrl.wam.eval import frame_prediction, save_strips
        paths = sorted(p for g in args.data.split(",") for p in glob.glob(os.path.expanduser(g)) if p.endswith(".npz"))
        data = EpisodeData.load(paths)
        res = frame_prediction(wam, data, max_windows=args.max_windows, seed=args.seed)
        tag = "_".join(os.path.basename(paths[0]).split("_")[:2]) if paths else "data"   # e.g. ML10_test
        if args.strips:
            rng = np.random.default_rng(args.seed)
            long_eps = np.nonzero(data.ep_len >= 6)[0]
            pick = rng.choice(long_eps if len(long_eps) else np.arange(data.n_episodes), min(args.strips, data.n_episodes),
                              replace=False)
            res["strips"] = save_strips(wam, data, sorted(pick), os.path.join(base, f"strips_{tag}.png"))
        res["data"] = paths
        out = args.out or os.path.join(base, f"frames_{tag}.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "data"}, indent=1))
    print("->", out)


if __name__ == "__main__":
    main()
