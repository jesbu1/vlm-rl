"""Collect world-action-model episodes on LIBERO (format: ``vlmrl/wam/data.py``): turn-level moves (xyz cm in the VLM's
camera-aligned frame, ``vlmrl.envs.libero``, plus grip) executed by LIBERO's straight-line OSC controller
(``vlmrl.flexpi.libero_sim.Mover``, method ``straight``; deterministic given the state, no Flex-π). Runs in an
environment with LIBERO and robosuite (e.g. Flex-π's), this repo on ``PYTHONPATH``. No per-task code: everything
comes from the task's BDDL goal and its demonstrations.

Each episode starts from one of
* ``demo``: a demonstration's initial scene (its waypoints, ``libero_sim.waypoints``, are the expert);
* ``init``: one of the benchmark's start states, a demonstration retargeted to it (``libero_sim.retarget``);
* ``branch``: a demonstration's recorded state at a random step (``--branches`` episodes from the same state: different
  moves from the same observation);

and is driven by the waypoint expert with ``NoiseMix`` noise and random moves, or (``--play``) by task-agnostic play
(``PlayPolicy``: carry / push / poke) with one scene object drawn per episode. Recorded per observation: the agentview
image (upright, ``--image-size``), the hand (cm, world frame) and gripper opening, the BDDL goal's first object minus
the hand and its target minus the hand (cm, the move frame; NaN when the predicate has no target), the move, the
expert's move, LIBERO's success.

    python scripts/libero_wam_collect.py --libero-root <LIBERO> --hdf5-dir <hdf5> --out data/libero_wam/train \\
        --tasks libero_90:0-89 libero_spatial:0-6 libero_object:0-6 libero_goal:0-9 libero_10:0-9 \\
        --episodes 250 --per-shard 50 --workers 60
    python scripts/libero_wam_collect.py ... --eval --out data/libero_wam/eval --tasks libero_spatial:7-9 \\
        libero_object:7-9 libero_spatial_swap:0-6 libero_object_swap:0-6 --episodes 40 --play 0
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MAX_TURNS = {"libero_10": 30, "libero_90": 30}


def make_env(suite: str, tid: int, size: int, seed: int):
    """An agentview-only LIBERO env (no depth, no wrist camera: what the VLM and the WAM see) and its instruction."""
    import pathlib

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    from vlmrl.flexpi.libero_sim import instruction
    bench = benchmark.get_benchmark_dict()[suite]()
    task = bench.get_task(tid)
    env = OffScreenRenderEnv(bddl_file_name=str(pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder /
                                                task.bddl_file), camera_heights=size, camera_widths=size,
                             camera_names=["agentview"], camera_depths=False, hard_reset=False)
    env.seed(seed)
    text = instruction(suite, task.language, getattr(env, "language_instruction", task.language))
    return env, text, bench.get_task_init_states(tid), task.name


def goal_entities(env) -> tuple[str | None, str | None]:
    """The BDDL goal's first object and its target (``(On|In obj target)``; a one-argument predicate, e.g. ``(Open
    drawer)``: that object and no target)."""
    for g in env.env.parsed_problem["goal_state"]:
        g = [str(x) for x in g]
        if len(g) >= 3:
            return g[1], (g[2] if g[0].lower() in ("on", "in") else None)
        if len(g) == 2:
            return g[1], None
    return None, None


class Recorder:
    """Builds an ``Episode`` from LIBERO observations (the move frame: ``server.VLM_TO_WORLD``)."""

    def __init__(self, env, size, obj, target):
        self.env, self.size, self.obj, self.target = env, size, obj, target

    def obs(self, o, moved, path, play_obj=None):
        from vlmrl.flexpi.libero_sim import eef, entity_pos
        from vlmrl.flexpi.server import VLM_TO_WORLD, vlm_image
        hand = eef(o)
        rel = lambda p: (VLM_TO_WORLD.T @ (np.asarray(p) - hand) * 100.0).astype(np.float32)

        def offset(name):
            try:
                return rel(entity_pos(self.env, name)) if name else np.full(3, np.nan, np.float32)
            except (KeyError, AttributeError):
                return np.full(3, np.nan, np.float32)

        off, goal = offset(self.obj), offset(self.target)
        state = np.r_[hand * 100.0, np.clip(o["robot0_gripper_qpos"][0] / 0.04, 0, 1)].astype(np.float32)
        ex = {"object_offset": off, "goal_offset": goal, "moved": np.asarray(moved, np.float32), "path": path}
        if play_obj is not None:
            ex["play_offset"] = rel(o[play_obj + "_pos"])
        return NS(image=vlm_image(o, self.size), state=state, extras=ex)


class Expert:
    """A demonstration's waypoints in turn (as ``server.expert``): a waypoint the last move did not reach (1.5 cm, or
    the wrong grip) is issued again."""

    def __init__(self, wps):
        self.wps, self.i = list(wps), 0

    def move(self, hand, grip) -> np.ndarray:
        from vlmrl.flexpi.server import VLM_TO_WORLD
        if not self.wps:
            return np.zeros(4, np.float32)
        last = self.wps[self.i - 1] if self.i > 0 else None
        if last is not None and (np.linalg.norm(last[0] - hand) > 0.015 or last[1] != grip):
            target, g = last
        else:
            target, g = self.wps[min(self.i, len(self.wps) - 1)]
            self.i = min(self.i + 1, len(self.wps))
        return np.r_[VLM_TO_WORLD.T @ (np.asarray(target) - hand) * 100.0, -1.0 if g > 0 else 1.0].astype(np.float32)


def run_job(job):
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["MUJOCO_EGL_DEVICE_ID"] = str(job["gpu"])
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    path = job["path"]
    if os.path.exists(path):
        return path, 0, 0.0, 0
    import h5py

    from vlmrl.flexpi.libero_sim import (SUITE_STEPS, Mover, eef, goal_positions, objects, restore, retarget,
                                         settle, waypoints)
    from vlmrl.flexpi.runtime import add_paths
    from vlmrl.flexpi.server import VLM_TO_WORLD
    from vlmrl.wam.data import Episode, NoiseMix, PlayPolicy, clip_move, random_move, save_episodes
    add_paths(job["repo"], job["libero_root"])
    t0 = time.time()
    rng = np.random.default_rng(job["seed"])
    suite, tid = job["suite"], job["task_id"]
    env, text, inits, name = make_env(suite, tid, job["size"], job["seed"])
    base = "_".join(suite.split("_")[:2])
    with h5py.File(os.path.join(job["hdf5_dir"], base, f"{name}_demo.hdf5")) as f:
        keys = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))[:job["demos"]]
        demos = [(f["data"][k]["states"][:], f["data"][k]["obs/ee_pos"][:], f["data"][k]["actions"][:, 6]) for k in keys]
    env.reset()
    obj, target = goal_entities(env)
    rec = Recorder(env, job["size"], obj, target)
    mix = NoiseMix(p_play=0.0)
    budget, max_turns = SUITE_STEPS.get(base, 400), MAX_TURNS.get(base, 20)
    frame = np.asarray(VLM_TO_WORLD, np.float32)
    episodes, n_succ, branch_state = [], 0, None
    while len(episodes) < job["episodes"]:
        mode = rng.choice(["demo", "init", "branch"], p=job["modes"])
        k = int(rng.integers(len(demos)))
        states, ee, g = demos[k]
        env.reset()
        mover = Mover(env, text, "straight", max_steps=64)
        meta = {"benchmark": suite, "split": job["split"], "task": tid, "bench_seed": 0, "instruction": text,
                "seed": k, "kind": mode}
        if mode == "branch":
            if branch_state is None or branch_state[2] <= 0:      # a new branch point: several episodes from it
                branch_state = [k, int(rng.integers(5, max(6, len(states) - 20))), job["branches"]]
            k, t, _ = branch_state
            branch_state[2] -= 1
            states, ee, g = demos[k]
            o = restore(env, states[t], grip=float(g[t - 1]))
            mover.grip = 1.0 if g[t - 1] > 0 else -1.0
            wps = [(p, q) for p, q, i in waypoints(ee, g, index=True) if i > t]
            meta.update(seed=k, t=t)
        elif mode == "demo":
            o = settle(env, env.set_init_state(states[0]), 10)
            wps = waypoints(ee, g)
        else:
            i = int(rng.integers(len(inits)))
            o = settle(env, env.set_init_state(inits[i]), 30)
            here, st = goal_positions(env), env.get_sim_state()
            env.set_init_state(states[0])
            there = goal_positions(env)
            o = env.set_init_state(st)
            wps = retarget(waypoints(ee, g), there, here)
            meta.update(init=i)
        expert = Expert(wps)
        play = PlayPolicy(rng, job["max_delta"]) if rng.random() < job["play"] else None
        play_obj = None
        if play is not None:
            names = sorted(objects(o))
            play_obj = names[int(rng.integers(len(names)))] if names else None
            sig, rp = -1.0, 1.0
        else:
            sig, rp = mix.draw(rng)
        meta.update(noise=sig, random_p=rp)
        ep = Episode(env_name=f"{suite}:{tid}", meta=meta)
        steps = 0
        obs = rec.obs(o, np.zeros(3), 0, play_obj)
        ep.add_obs(obs, expert.move(eef(o), mover.grip))
        first = mode == "branch"
        for turn in range(max_turns):
            lab = ep.steps["expert_action"][-1]
            if play is not None:
                po = NS(extras={"object_offset": obs.extras.get("play_offset", np.zeros(3))})
                a, rnd = play.act(po), True
            elif first:                                             # a branch: its first move is the varied one
                a, rnd = _branch_move(rng, lab, len(ep.steps["image"]), job["max_delta"]), True
            elif rng.random() < rp:
                a, rnd = random_move(rng, lab, job["max_delta"]), True
            else:
                a, rnd = np.r_[lab[:3] + rng.normal(0, max(sig, 0.0), 3), lab[3]].astype(np.float32), False
            first = False
            a = clip_move(a, job["max_delta"])
            ep.add_action(a, rnd)
            p0 = eef(o)
            grip = None if abs(a[3]) < 1e-6 else (1.0 if a[3] < 0 else -1.0)      # VLM: < 0 close; LIBERO: +1 close
            r = mover.move(o, p0 + VLM_TO_WORLD @ a[:3] / 100.0, grip)
            o, steps = r.obs, steps + r.steps
            obs = rec.obs(o, VLM_TO_WORLD.T @ (eef(o) - p0) * 100.0, steps, play_obj)
            done = bool(mover.success)
            ep.add_obs(obs, expert.move(eef(o), mover.grip), done)
            if done or steps >= budget:
                ep.meta["end"] = "success" if done else "truncated"
                break
        else:
            ep.meta["end"] = "max_turns"
        n_succ += ep.meta["end"] == "success"
        episodes.append(ep)
    env.close()
    save_episodes(path, episodes, frame)
    return path, len(episodes), time.time() - t0, n_succ


def _branch_move(rng, e, _t, max_delta):
    """The varied first move of a branch: the expert's, turned, random, or the other grip."""
    a = np.array(e, np.float64)
    u = rng.random()
    if u < 0.25:
        pass
    elif u < 0.5:
        th = rng.uniform(np.pi / 3, np.pi) * rng.choice([-1, 1])
        c, s = np.cos(th), np.sin(th)
        a[:2] = [c * a[0] - s * a[1], s * a[0] + c * a[1]]
    elif u < 0.85:
        d = rng.normal(size=3)
        a[:3] = d / np.linalg.norm(d) * rng.uniform(3, max_delta)
    else:
        a[3] = -a[3] if abs(a[3]) > 0 else 1.0
    return a.astype(np.float32)


def write_meta(a, tasks):
    import json

    from vlmrl.flexpi.runtime import add_paths
    from vlmrl.flexpi.server import readable
    add_paths(a.repo, a.libero_root)
    path = os.path.join(a.out, "tasks.json")
    meta = json.load(open(path)) if os.path.exists(path) else {}
    for suite, tid in tasks:
        env, text, _, _ = make_env(suite, tid, 64, 0)
        env.reset()
        obj, target = goal_entities(env)
        meta[f"{suite}:{tid}"] = {"instruction": text, "object": readable(obj) if obj else None,
                                  "target": readable(target) if target else None}
        env.close()
        print(f"{suite}:{tid}", meta[f"{suite}:{tid}"], flush=True)
    json.dump(meta, open(path, "w"), indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default=os.path.expanduser("~/projects/flexpi_dev/flex-pi"),
                   help="a Flex-π checkout (its LIBERO setup helpers)")
    p.add_argument("--libero-root", required=True)
    p.add_argument("--hdf5-dir", required=True)
    p.add_argument("--tasks", nargs="+", required=True, help="suite:a-b")
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=250, help="per task")
    p.add_argument("--per-shard", type=int, default=50)
    p.add_argument("--demos", type=int, default=45, help="the first demonstrations of each task (the rest held out)")
    p.add_argument("--modes", default="0.35,0.35,0.3", help="shares of demo / init / branch starts")
    p.add_argument("--branches", type=int, default=4, help="episodes per branch point")
    p.add_argument("--play", type=float, default=0.5, help="share of task-agnostic play episodes")
    p.add_argument("--max-delta", type=float, default=15.0, help="cm per move")
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--eval", action="store_true", help="evaluation shards (split=test)")
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--meta", action="store_true", help="only write <out>/tasks.json: each task's instruction and BDDL "
                   "goal object / target (readable), what the text interface names")
    a = p.parse_args()
    from vlmrl.envs.libero import parse_tasks
    os.makedirs(a.out, exist_ok=True)
    if a.meta:
        return write_meta(a, parse_tasks(a.tasks))
    gpus = [int(g) for g in a.gpus.split(",")]
    modes = [float(x) for x in a.modes.split(",")]
    jobs = []
    tasks = parse_tasks(a.tasks)
    for s in range(-(-a.episodes // a.per_shard)):           # shard 0 of every task first: early data covers all tasks
        for j, (suite, tid) in enumerate(tasks):
            jobs.append({"suite": suite, "task_id": tid, "episodes": min(a.per_shard, a.episodes - s * a.per_shard),
                         "path": os.path.join(a.out, f"{suite}_{tid}_s{s}.npz"), "seed": a.seed * 100003 + j * 101 + s,
                         "gpu": gpus[len(jobs) % len(gpus)], "repo": a.repo, "libero_root": a.libero_root,
                         "hdf5_dir": a.hdf5_dir, "demos": a.demos, "modes": modes, "branches": a.branches,
                         "play": a.play, "max_delta": a.max_delta, "size": a.image_size,
                         "split": "test" if a.eval else "train"})
    t0 = time.time()
    n = s = 0
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for path, k, sec, succ in pool.imap_unordered(run_job, jobs):
            n, s = n + k, s + succ
            print(f"{os.path.basename(path)}: {k} episodes ({succ} successes) in {sec:.0f}s; total {n}, "
                  f"{time.time() - t0:.0f}s", flush=True)
    print(f"done: {n} episodes, {s} successes")


if __name__ == "__main__":
    main()
