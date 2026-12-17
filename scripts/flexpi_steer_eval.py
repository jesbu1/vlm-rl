"""Validate steering Flex-π with turn-level moves (hand target + gripper) in the real LIBERO simulator.

Runs in Flex-π's environment with this repo on PYTHONPATH (docs/environments/libero.md). Subcommands:

* ``policy``: Flex-π's own policy on a few episodes of a task (the reproduction check; our runtime, not their eval).
* ``reach``: from LIBERO start states (after a random number of Flex-π policy steps, so some hold objects), command
  random displacements and targets above the scene's objects, and execute each with every method from the same
  simulator state. Reports the final hand error, how often the target is reached (< 2 cm) and the cosine between the
  commanded and achieved displacement.
* ``scripted``: task success when a scripted pick-and-place intent (BDDL goal objects, simulator positions) drives
  it, on benchmark start states of a standard suite or a LIBERO-PRO perturbed one.
* ``waypoints``: task success when demonstrations' hand paths, simplified to a few (xyz, grip) moves, drive the robot
  from the demonstration's own initial state (LIBERO's hdf5 files), per method; plus Flex-π's own policy and the
  demonstration's actions replayed open loop from the same state.

Every run writes one JSON line per trial to ``--out``; ``summarize`` prints the tables.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np


def _fp(a):
    """Flex-π, or with ``--wam`` the native-chunk WAM (methods ``wam``, ``wam2d``, ``wampolicy``) as the runtime."""
    if a.wam:
        from vlmrl.flexpi.runtime import add_paths
        from vlmrl.wam.native_wam import NativeWAMRuntime
        add_paths(a.repo, a.libero_root)
        return NativeWAMRuntime(a.wam, policy_steps=a.wam_steps, seed=a.seed, no_wrist=a.wam_no_wrist,
                                guidance=a.wam_guidance, trust_base=a.wam_trust_base, q=a.wam_q,
                                q_guidance=a.wam_q_guidance, fixed_noise=a.wam_fixed_noise)
    from vlmrl.flexpi.runtime import FlexPi
    fp = FlexPi(a.repo, a.ckpt, intrinsics=a.intrinsics, steps=a.steps, seed=a.seed, libero_root=a.libero_root)
    if getattr(a, "cond", None):           # a command-conditioned fine-tune's adapters, active in the policy too
        from vlmrl.flexpi import cond
        cond.load(fp.model, a.cond)
    return fp


def _unsteered(method: str) -> bool:
    return method in ("policy", "wampolicy")


def _emit(out, rec):
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def cmd_policy(a):
    from vlmrl.flexpi.libero_sim import SUITE_STEPS, Mover, libero_task, settle
    fp = _fp(a)
    for task_id in a.tasks:
        env, text, inits = libero_task(a.suite, task_id, a.seed)
        for k in range(a.trials):
            env.reset()
            obs = settle(env, env.set_init_state(inits[k % len(inits)]), 30)
            m = Mover(env, text, "policy", fp)
            t0 = time.time()
            obs, steps = m.policy_steps(obs, SUITE_STEPS[a.suite])
            _emit(a.out, {"kind": "policy", "suite": a.suite, "task": task_id, "trial": k, "success": m.success,
                          "steps": steps, "sec": time.time() - t0, "calls": m.calls})
        env.close()


def _targets(obs, rng, n_random, n_object):
    from vlmrl.flexpi.libero_sim import eef, objects
    p = eef(obs)
    out = []
    for _ in range(n_random):
        d = rng.normal(size=3)
        d[2] = abs(d[2]) * (1 if rng.random() < 0.6 else -0.5)
        d = d / np.linalg.norm(d) * rng.uniform(0.05, 0.15)
        out.append(("random", p + d))
    objs = list(objects(obs).items())
    for _ in range(n_object if objs else 0):
        name, q = objs[rng.integers(len(objs))]
        out.append((f"above:{name}", q + np.array([0, 0, 0.08])))
    return out


def cmd_reach(a):
    from vlmrl.flexpi.libero_sim import Mover, eef, libero_task, restore, settle
    fp = _fp(a)
    rng = np.random.default_rng(a.seed)
    for suite in a.suites:
        for task_id in a.tasks:
            env, text, inits = libero_task(suite, task_id, a.seed)
            for k in range(a.states):
                env.reset()
                obs = settle(env, env.set_init_state(inits[k % len(inits)]), 30)
                warm = int(rng.integers(0, a.warm + 1))
                pol = Mover(env, text, "wampolicy" if a.wam else "policy", fp)
                obs, _ = pol.policy_steps(obs, warm)
                state = env.get_sim_state()
                grip = 1.0 if obs["robot0_gripper_qpos"][0] < 0.035 else -1.0     # fingers in: treat as closed
                for kind, target in _targets(obs, rng, a.random_targets, a.object_targets):
                    for method in a.methods:
                        obs0 = restore(env, state)
                        p0 = eef(obs0)
                        m = Mover(env, text, method, fp, replan=a.replan, max_steps=a.max_steps, strength=a.strength)
                        m.reset(grip)
                        t0 = time.time()
                        r = m.move(obs0, target)
                        cmd, got = target - p0, eef(r.obs) - p0
                        cos = float(cmd @ got / (np.linalg.norm(cmd) * np.linalg.norm(got) + 1e-9))
                        from vlmrl.wam.native import project_agentview
                        uv = project_agentview(env, np.stack([target, eef(r.obs)]))     # the image-space error
                        px = float(np.linalg.norm(uv[0] - uv[1]) * 128)                 # (pixels of a 128 frame)
                        _emit(a.out, {"kind": "reach", "suite": suite, "task": task_id, "state": k, "warm": warm,
                                      "target_kind": kind, "method": method, "dist": float(np.linalg.norm(cmd)),
                                      "error": r.error, "reached": r.reached, "steps": r.steps, "cos": cos,
                                      "px_error": px,
                                      "calls": m.calls, "sec": time.time() - t0})
            env.close()


def _demo_files(hdf5_dir, suite):
    return sorted(glob.glob(os.path.join(hdf5_dir, suite, "*.hdf5")))


def _task_for_file(bench, path):
    name = os.path.basename(path).replace("_demo.hdf5", "")
    for i in range(bench.n_tasks):
        if bench.get_task(i).name == name:
            return i
    raise KeyError(name)


def cmd_waypoints(a):
    import h5py
    from libero.libero import benchmark

    from vlmrl.flexpi.libero_sim import SUITE_STEPS, Mover, libero_task, settle, waypoints
    fp = _fp(a) if any(m != "straight" and m != "replay" for m in a.methods) else None
    bench = benchmark.get_benchmark_dict()[a.suite]()
    files = _demo_files(a.hdf5_dir, a.suite)
    for path in files:
        task_id = _task_for_file(bench, path)
        if a.tasks and task_id not in a.tasks:
            continue
        env, text, _ = libero_task(a.suite, task_id, a.seed)
        with h5py.File(path) as f:
            demos = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))[a.demo_start:a.demo_start + a.demos]
            recs = [(d, f["data"][d]["states"][0], f["data"][d]["obs/ee_pos"][:], f["data"][d]["actions"][:]) for d in demos]
        for d, s0, ee, act in recs:
            wps = waypoints(ee, act[:, 6], a.tol_rdp)
            for method in a.methods:
                env.reset()
                obs = settle(env, env.set_init_state(s0), a.settle)
                budget = SUITE_STEPS[a.suite]
                t0 = time.time()
                m = Mover(env, text, "straight" if method == "replay" else method, fp, replan=a.replan,
                          max_steps=a.max_steps, strength=a.strength)
                errs, steps = [], 0
                if method == "replay":
                    for u in act:
                        obs = m._step(u)
                        steps += 1
                elif _unsteered(method):
                    obs, steps = m.policy_steps(obs, budget)
                else:
                    for target, g in wps:
                        if steps >= budget or m.success:
                            break
                        r = m.move(obs, target, g)
                        obs, steps = r.obs, steps + r.steps
                        errs.append(r.error)
                    if not m.success:          # the last move done: hold still a moment (objects settle)
                        for _ in range(10):
                            obs = m._step([0, 0, 0, 0, 0, 0, m.grip])
                _emit(a.out, {"kind": "waypoints", "suite": a.suite, "task": task_id, "demo": d, "method": method,
                              "success": m.success, "steps": steps, "moves": len(wps), "demo_len": len(act),
                              "mean_error": float(np.mean(errs)) if errs else None, "calls": m.calls,
                              "sec": time.time() - t0})
        env.close()


def _base_suite(suite: str) -> str:
    """LIBERO-PRO's perturbed suites are named after the standard one: libero_spatial_swap -> libero_spatial."""
    parts = suite.split("_")
    return "_".join(parts[:2])


def _demo_moves(a, suite, task_name):
    """Moves from the first ``--demos`` demonstrations of the standard task with this name, and the positions of its
    goal objects and targets in each demonstration's initial scene."""
    import h5py
    from libero.libero import benchmark

    from vlmrl.flexpi.libero_sim import goal_positions, libero_task, waypoints
    base = _base_suite(suite)
    bench = benchmark.get_benchmark_dict()[base]()
    tid = [bench.get_task(i).name for i in range(bench.n_tasks)].index(task_name)
    env, _, _ = libero_task(base, tid, a.seed)
    out = []
    with h5py.File(os.path.join(a.hdf5_dir, base, f"{task_name}_demo.hdf5")) as f:
        for d in sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))[a.demo_start:a.demo_start + a.demos]:
            g = f["data"][d]
            env.reset()
            env.set_init_state(g["states"][0])
            out.append((waypoints(g["obs/ee_pos"][:], g["actions"][:, 6], a.tol_rdp), goal_positions(env)))
    env.close()
    return out


def cmd_scripted(a):
    """Task success when a command source drives the robot through moves, on a suite's benchmark start states (a
    standard suite: in distribution; a LIBERO-PRO one, ``--libero-root`` a LIBERO-PRO checkout: out of distribution),
    per method, plus Flex-π's own policy. ``--source bddl``: a scripted pick-and-place intent (objects from the BDDL
    goal, positions from the simulator); ``--source demo``: a demonstration's moves of the same standard task,
    retargeted to where the goal's objects and targets are now."""
    from libero.libero import benchmark

    from vlmrl.flexpi.libero_sim import (SUITE_STEPS, Mover, goal_positions, libero_task, pick_place_moves, retarget,
                                         settle)
    fp = _fp(a) if any(m != "straight" for m in a.methods) else None
    budget = SUITE_STEPS.get(_base_suite(a.suite), 400)
    bench = benchmark.get_benchmark_dict()[a.suite]()
    for task_id in a.tasks:
        demos = _demo_moves(a, a.suite, bench.get_task(task_id).name) if a.source == "demo" else None
        env, text, inits = libero_task(a.suite, task_id, a.seed)
        for k in range(a.trials):
            for method in a.methods:
                env.reset()
                obs = settle(env, env.set_init_state(inits[k % len(inits)]), 30)
                if demos:
                    wps, demo_goals = demos[k % len(demos)]
                    moves = retarget(wps, demo_goals, goal_positions(env))
                else:
                    moves = pick_place_moves(env)
                m = Mover(env, text, method, fp, replan=a.replan, max_steps=a.max_steps, strength=a.strength)
                t0, steps, errs = time.time(), 0, []
                if _unsteered(method):
                    obs, steps = m.policy_steps(obs, budget)
                elif moves:
                    for target, g in moves:
                        if steps >= budget or m.success:
                            break
                        r = m.move(obs, target, g)
                        obs, steps = r.obs, steps + r.steps
                        errs.append(r.error)
                    for _ in range(0 if m.success else 10):
                        obs = m._step([0, 0, 0, 0, 0, 0, m.grip])
                _emit(a.out, {"kind": f"scripted_{a.source}", "suite": a.suite, "task": task_id, "trial": k,
                              "method": method, "instruction": text, "moves": len(moves), "success": m.success,
                              "steps": steps, "mean_error": float(np.mean(errs)) if errs else None, "calls": m.calls,
                              "sec": time.time() - t0})
        env.close()


def cmd_summarize(a):
    rows = [json.loads(l) for p in a.files for l in open(p) if l.strip()]
    by = {}
    for r in rows:
        key = (r["kind"], r.get("suite"), r.get("method", "policy"), r.get("target_kind", "").split(":")[0])
        by.setdefault(key, []).append(r)
    for key in sorted(by):
        rs = by[key]
        if key[0] == "reach":
            e = np.array([r["error"] for r in rs])
            print(f"{key}: n={len(rs)} error median {100 * np.median(e):.1f} cm mean {100 * e.mean():.1f} reached "
                  f"{np.mean([r['reached'] for r in rs]):.2f} cos {np.mean([r['cos'] for r in rs]):.2f} "
                  f"steps {np.mean([r['steps'] for r in rs]):.0f}"
                  + (f" image error median {np.median([r['px_error'] for r in rs]):.1f} px" if "px_error" in rs[0] else ""))
        else:
            print(f"{key}: n={len(rs)} success {np.mean([r['success'] for r in rs]):.2f} "
                  f"steps {np.mean([r['steps'] for r in rs]):.0f} sec/ep {np.mean([r['sec'] for r in rs]):.0f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("policy", "reach", "waypoints", "scripted"):
        s = sub.add_parser(name)
        s.add_argument("--repo", required=True, help="the flex-pi checkout")
        s.add_argument("--ckpt", required=True)
        s.add_argument("--intrinsics", required=True, help="a suite's meta/camera_intrinsics.json")
        s.add_argument("--out", required=True)
        s.add_argument("--steps", type=int, default=4, help="denoising steps")
        s.add_argument("--seed", type=int, default=0)
        s.add_argument("--replan", type=int, default=8)
        s.add_argument("--max-steps", type=int, default=64, help="per move")
        s.add_argument("--strength", type=float, default=0.5, help="SDEdit noise level")
        s.add_argument("--methods", nargs="+", default=["straight", "project", "sdedit_project", "guide", "policy"])
        s.add_argument("--tasks", type=int, nargs="*", default=[0])
        s.add_argument("--libero-root", default=None, help="a LIBERO tree other than Flex-π's submodule (LIBERO-PRO)")
        s.add_argument("--wam", default=None, help="a native-chunk WAM checkpoint instead of Flex-π (wam* methods)")
        s.add_argument("--wam-steps", type=int, default=10, help="the WAM policy's denoising steps")
        s.add_argument("--wam-no-wrist", action="store_true", help="the WAM without its wrist camera input")
        s.add_argument("--wam-guidance", type=float, default=1.0, help="classifier-free guidance on the steering")
        s.add_argument("--wam-trust-base", default="none", help="wamtrust / wamproject: the policy projected (none / 3d)")
        s.add_argument("--wam-q", type=float, default=None, help="the advantage quantile asked for (adv_input WAMs)")
        s.add_argument("--wam-q-guidance", type=float, default=1.0)
        s.add_argument("--wam-fixed-noise", action="store_true", help="the WAM policy from the same noise every chunk")
        s.add_argument("--demo-start", type=int, default=0, help="the first demonstration used (45: held out of "
                                                                 "the WAM's data)")
        s.add_argument("--cond", default=None, help="flexpi_cond_train.py's checkpoint: its LoRA adapters stay on (does "
                                                    "the fine-tune change the policy?)")
    sp = sub.choices["policy"]
    sp.add_argument("--suite", default="libero_spatial")
    sp.add_argument("--trials", type=int, default=3)
    sr = sub.choices["reach"]
    sr.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_goal"])
    sr.add_argument("--states", type=int, default=3)
    sr.add_argument("--warm", type=int, default=60, help="up to this many Flex-π policy steps before commanding")
    sr.add_argument("--random-targets", type=int, default=2)
    sr.add_argument("--object-targets", type=int, default=2)
    sw = sub.choices["waypoints"]
    sw.add_argument("--hdf5-dir", required=True)
    sw.add_argument("--suite", default="libero_spatial")
    sw.add_argument("--demos", type=int, default=3)
    sw.add_argument("--tol-rdp", type=float, default=0.02)
    sw.add_argument("--settle", type=int, default=10)
    sc = sub.choices["scripted"]
    sc.add_argument("--suite", default="libero_spatial")
    sc.add_argument("--trials", type=int, default=3)
    sc.add_argument("--source", choices=["bddl", "demo"], default="demo")
    sc.add_argument("--hdf5-dir", default=None, help="LIBERO's hdf5 demonstrations (for --source demo)")
    sc.add_argument("--demos", type=int, default=3)
    sc.add_argument("--tol-rdp", type=float, default=0.02)
    ss = sub.add_parser("summarize")
    ss.add_argument("files", nargs="+")
    a = p.parse_args()
    if getattr(a, "repo", None):
        from vlmrl.flexpi.runtime import add_paths
        add_paths(a.repo, a.libero_root)
    {"policy": cmd_policy, "reach": cmd_reach, "waypoints": cmd_waypoints, "scripted": cmd_scripted,
     "summarize": cmd_summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
