"""Behaviour-cloning data with the executor the policy will be deployed on: the demonstration-waypoint expert (the
server's ``/env/expert``, ``bc_steps``' expert on ``env=libero``) driven closed loop through a running
``vlmrl.flexpi.server`` whose ``--method`` executes the moves (e.g. ``wamtrust`` with ``--wam <wam.pt>``). Each turn
the expert's move is computed from the simulator's true hand position, so it re-plans after the executor's error.
Episodes are saved in the policy's turn format (image + text -> reply; ``vlmrl.rollout.save_trajectories``), failures
included and flagged; train on them with ``bc_data`` (``bc_success_only`` keeps the successful ones).

Every (task, demonstration) pair once: batches of ``--batch`` slots over ``--batch-tasks`` tasks at a time (so the
server's workers keep their envs: workers x ``--envs-per-worker`` >= ``--batch-tasks``), one shard per batch,
skipped when it exists (a rerun resumes). Training tasks and demonstrations only: held-out tasks (libero_spatial /
libero_object 7-9, LIBERO-90's duplicates of them), LIBERO-PRO / LIBERO-PLUS suites and demonstrations >= 45 are
refused.

    python scripts/libero_expert_collect.py --url http://localhost:8775 --out data/libero_expert_wam \\
        --tasks libero_90:0-51 libero_90:54-89 libero_spatial:0-6 libero_object:0-6 libero_goal:0-9 libero_10:0-9 \\
        --demos 0-44
    python scripts/libero_expert_collect.py --summary data/libero_expert_wam      # success per suite / task
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import time

import numpy as np

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90")
HELDOUT = {("libero_spatial", i) for i in (7, 8, 9)} | {("libero_object", i) for i in (7, 8, 9)} | \
    {("libero_90", 52), ("libero_90", 53)}           # LIBERO-90's milk / orange-juice tasks = held-out object 7 / 9
MAX_DEMO = 45


def summary(out: str):
    rows = [json.loads(x) for f in sorted(glob.glob(os.path.join(out, "log*.jsonl"))) for x in open(f)]
    if not rows:
        print("no episodes")
        return
    by_suite, by_task = collections.defaultdict(list), collections.defaultdict(list)
    for r in rows:
        by_suite[r["task"].split(":")[0]].append(r["success"])
        by_task[r["task"]].append(r["success"])
    ends = collections.Counter(r["end_reason"] for r in rows)
    print(f"{len(rows)} episodes, {len(by_task)} tasks: expert success {np.mean([r['success'] for r in rows]):.3f}; "
          f"turns {np.mean([r['turns'] for r in rows]):.1f}, steps {np.mean([r['steps'] for r in rows]):.0f}; "
          f"ends {dict(ends)}")
    for s, v in sorted(by_suite.items()):
        print(f"  {s:16s} {np.mean(v):.3f}  ({len(v)} episodes)")
    zero = sorted(t for t, v in by_task.items() if not any(v))
    print(f"  tasks never solved ({len(zero)}): {' '.join(zero)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://localhost:8775")
    p.add_argument("--out", default=None)
    p.add_argument("--tasks", nargs="+", default=[])
    p.add_argument("--demos", default="0-44", help="demonstration indices, lo-hi")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--batch-tasks", type=int, default=16)
    p.add_argument("--max-turns", type=int, default=24, help="as the clone's env (experiment=libero_flexpi)")
    p.add_argument("--max-delta", type=float, default=15.0)
    p.add_argument("--no-object-text", action="store_true", help="drop the goal objects' offsets from the text")
    p.add_argument("--group", default="expert_collect", help="the server's client group")
    p.add_argument("--summary", default=None, help="print the success of a collection and exit")
    a = p.parse_args()
    if a.summary:
        return summary(a.summary)
    assert a.out, "--out is required to collect"
    from vlmrl.envs.libero import make_libero, parse_tasks
    from vlmrl.rollout import expert_rollout, save_trajectories
    tasks = parse_tasks(a.tasks)
    lo, _, hi = a.demos.partition("-")
    demos = list(range(int(lo), int(hi or lo) + 1))
    bad = [t for t in tasks if t in HELDOUT or t[0] not in SUITES]
    assert not bad, f"held-out / evaluation-only tasks: {bad}"
    assert max(demos) < MAX_DEMO, f"demonstrations {MAX_DEMO}+ are held out (evaluation of the WAM)"
    os.makedirs(a.out, exist_ok=True)
    bundle = make_libero(url=a.url, server_group=a.group, train_tasks=[f"{s}:{t}" for s, t in tasks], eval_tasks=[],
                         max_turns=a.max_turns, max_delta=a.max_delta, object_text=not a.no_object_text,
                         bc_controller=None)
    instr = bundle.bc_sampler.instructions
    env = bundle.make_vec_env()
    per = max(1, a.batch // a.batch_tasks)
    groups = [tasks[i:i + a.batch_tasks] for i in range(0, len(tasks), a.batch_tasks)]
    t_start, n_done = time.time(), 0
    for gi, group in enumerate(groups):
        for j in range(0, len(demos), per):
            ds = demos[j:j + per]
            path = os.path.join(a.out, f"g{gi:03d}_d{ds[0]:02d}-{ds[-1]:02d}.npz")
            if os.path.exists(path):
                continue
            starts = [{"suite": s, "task_id": t, "demo": d, "env_name": f"{s}:{t}", "instruction": instr[f"{s}:{t}"]}
                      for (s, t) in group for d in ds]
            t0 = time.time()
            trajs = expert_rollout(env, bundle.interface, bundle.expert, starts, list(range(len(starts))),
                                   bundle.max_turns, max_images=1)
            save_trajectories(path, trajs)
            with open(os.path.join(a.out, "log.jsonl"), "a") as f:
                for st, tr in zip(starts, trajs):
                    last = tr.turns[-1].result.info if tr.turns else {}
                    f.write(json.dumps({"task": st["env_name"], "demo": st["demo"], "success": bool(tr.success),
                                        "end_reason": tr.end_reason, "turns": len(tr.turns),
                                        "steps": int(last.get("steps", 0)), "shard": os.path.basename(path)}) + "\n")
            n_done += len(trajs)
            print(f"[collect] {os.path.basename(path)}: {len(trajs)} episodes, success "
                  f"{np.mean([t.success for t in trajs]):.2f}, {time.time() - t0:.0f} s "
                  f"({n_done} episodes in {(time.time() - t_start) / 60:.1f} min)", flush=True)
    env.close()
    summary(a.out)


if __name__ == "__main__":
    main()
