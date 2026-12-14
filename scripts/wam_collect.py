"""Collect WAM training / evaluation episodes: Metaworld's scripted experts with DART noise and random moves, through
``MetaWorldVecEnv(action_frame="camera")`` (format: ``vlmrl/wam/data.py``). Needs metaworld + a headless renderer.

    # training pool: ML1:<task> variations of benchmark seeds >= 1000, minus any within 0.5 mm of an evaluation
    # variation (MT10 train, ML10 train / test, ML45 test at seed 0); 100 episodes per shard (one seed's pool, cycled)
    python scripts/wam_collect.py train --out data/wam/train --tasks ML45 --episodes 300 --workers 40
    python scripts/wam_collect.py train --out data/wam/train --tasks MT10,ML10 --episodes 1200 --workers 40
    # evaluation sets: every variation of MT10 train, ML10 train / test, ML45 test at seed 0, one episode each
    python scripts/wam_collect.py eval --out data/wam/eval --workers 30
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

EVAL_SETS = (("MT10", "train"), ("ML10", "train"), ("ML10", "test"), ("ML45", "test"))


def _init_worker(gpus):
    ident = mp.current_process()._identity
    os.environ["MUJOCO_GL"] = os.environ.get("MUJOCO_GL", "egl")
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpus[(ident[0] if ident else 0) % len(gpus)])


def run_job(job):
    from vlmrl.wam.data import NoiseMix, benchmark_variations, collect_episodes, save_episodes, variation_pool
    path = job["path"]
    if os.path.exists(path):
        return path, 0, 0.0
    t0 = time.time()
    rng = np.random.default_rng(job["rng"])
    if job["kind"] == "train":
        pool = variation_pool(job["env_name"], [job["bench_seed"]], job.get("exclude"), job.get("exclude_cm", 0.05))
        assert pool, f"no variations left for {job['env_name']}"
        order = np.concatenate([rng.permutation(len(pool)) for _ in range(-(-job["episodes"] // len(pool)))])
        starts = [pool[i] for i in order[:job["episodes"]]]
        bench = f"ML1:{job['env_name']}"
    else:
        starts = benchmark_variations(job["bench"], job["split"], [job["env_name"]])
        bench = job["bench"]
    eps, frame = collect_episodes(bench, starts, rng, NoiseMix(**job.get("mix", {})))
    save_episodes(path, eps, frame)
    return path, len(eps), time.time() - t0


def eval_rand_vecs() -> dict[str, np.ndarray]:
    """Every evaluation variation's rand_vec per task (training variations this close to one are skipped). Tasks whose
    variations are 1-D (drawer, window, button, door, sweep: one coordinate over ~20 cm) are densely covered by the
    evaluation sets' 100-150 variations, so only near-identical positions (``--exclude_cm``) can be excluded."""
    from vlmrl.wam.data import benchmark_variations
    out: dict[str, list] = {}
    for b, s in EVAL_SETS:
        for st, v in benchmark_variations(b, s):
            out.setdefault(st["env_name"], []).append(v)
    return {k: np.stack(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["train", "eval"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="ML45", help="train: task classes (see resolve_tasks)")
    ap.add_argument("--episodes", type=int, default=300, help="train: episodes per task")
    ap.add_argument("--per_shard", type=int, default=100)
    ap.add_argument("--seed_base", type=int, default=1000, help="train: first ML1 benchmark seed")
    ap.add_argument("--exclude_cm", type=float, default=0.05, help="train: skip variations this close to an eval one")
    ap.add_argument("--play", type=float, default=0.0, help="train: share of task-agnostic play episodes (PlayPolicy)")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--gpus", default="0,1", help="EGL devices, round-robin over workers")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    jobs = []
    if args.kind == "train":
        from vlmrl.wam.data import resolve_tasks
        tasks = resolve_tasks(args.tasks)
        excl = eval_rand_vecs()
        for ti, name in enumerate(tasks):
            for j in range((args.episodes + args.per_shard - 1) // args.per_shard):
                n = min(args.per_shard, args.episodes - j * args.per_shard)
                seed = args.seed_base + j
                jobs.append({"kind": "train", "env_name": name, "bench_seed": seed, "episodes": n,
                             "mix": {"p_play": args.play},
                             "exclude": excl.get(name), "exclude_cm": args.exclude_cm, "rng": [args.seed, ti, j],
                             "path": os.path.join(args.out, f"{name}_s{seed}.npz")})
    else:
        from vlmrl.envs.metaworld import benchmark, split_tasks
        for bi, (b, s) in enumerate(EVAL_SETS):
            for ti, name in enumerate(sorted(split_tasks(benchmark(b), s))):
                jobs.append({"kind": "eval", "bench": b, "split": s, "env_name": name, "rng": [args.seed, 1000 + bi, ti],
                             "path": os.path.join(args.out, f"{b}_{s}_{name}.npz")})
    print(f"{len(jobs)} jobs -> {args.out}", flush=True)
    gpus = [int(g) for g in args.gpus.split(",")]
    t0, n_ep = time.time(), 0
    with mp.get_context("spawn").Pool(args.workers, initializer=_init_worker, initargs=(gpus,), maxtasksperchild=4) as pool:
        for i, (path, n, sec) in enumerate(pool.imap_unordered(run_job, jobs)):
            n_ep += n
            print(f"[{i + 1}/{len(jobs)}] {os.path.basename(path)}: {n} episodes in {sec:.0f}s "
                  f"(total {n_ep}, {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
