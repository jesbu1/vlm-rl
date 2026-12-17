"""Collect native-action LIBERO traces for the chunk WAM (format: ``vlmrl/wam/native.py``). Runs in an environment
with LIBERO and robosuite (e.g. Flex-π's), this repo on ``PYTHONPATH``. No per-task code: the goal objects come from
the task's BDDL goal, the expert from its demonstrations.

Sources (``--source``):

* ``demos``: LIBERO's human demonstrations (the hdf5 files): every ``BLOCK``-th recorded state is rendered (the
  simulator's physics never steps), with the demonstration's actions between; the last row is the state after the
  final action (simulated), padded with still actions to a whole block. Policy labels.
* ``flexpi``: the Flex-π-steered episodes and counterfactual branches recorded by ``vlmrl.flexpi.server`` (frames at
  256, every 4 steps; ``scripts/flexpi_collect.py``): their frames re-oriented and downsampled; the goal objects,
  which the traces lack, from re-simulating their actions from the same start (physics only; a trace whose
  re-simulated hand leaves the recorded one by more than ``--max-drift`` cm is dropped). Policy labels.
* ``branch``: from demonstration states, ``--branch-steps`` native steps of one of: the demonstration's actions plus
  noise (``noised``), smooth random actions (``random``), LIBERO's straight-line controller toward a random target
  (``straight``). World-model data only.
* ``play``: task-agnostic play from a demonstration's initial scene (``vlmrl.wam.data.PlayPolicy``: carry / push / poke
  a random scene object, turn-level moves executed by the straight-line controller). World-model data only.
* ``wammoves``: from demonstration states, the probe's counterfactual commands executed by the WAM itself (``--wam``,
  trust-steered), each then finished by the straight-line controller along the demonstration's waypoints (world-model
  data, and value labels: success under that finisher).
* ``rerender`` (with ``--domain``): existing native shards (``--from``) re-rendered in a visual domain
  (``vlmrl.flexpi.domain``): demonstrations from their recorded states, every other trace by replaying its stored
  actions from the same start and env seed (``--like`` the source collection's arguments; Flex-π traces: the server's
  seed); a replayed hand that leaves the stored one by more than ``--max-drift`` cm drops the trace. The states are
  the replay's (the source's, up to that drift).

``--domain R`` renders any source in that domain (the target domain of docs/research_plan.md's Stage 2).

    python scripts/libero_native_collect.py --source demos --libero-root <LIBERO> --hdf5-dir <hdf5> \\
        --out data/libero_native/demos --tasks libero_90:0-89 libero_spatial:0-6 libero_object:0-6 \\
        libero_goal:0-9 libero_10:0-9 --demos 0-44 --workers 8 --gpus 0
    python scripts/libero_native_collect.py --source flexpi --traces 'data/wm_branches/*.npz,data/wm_episodes2/*.npz' ...
"""
from __future__ import annotations

import argparse
import glob
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vlmrl.flexpi.libero_sim import goal_entities  # noqa: E402
from vlmrl.wam.native import BLOCK  # noqa: E402

STILL = np.array([0, 0, 0, 0, 0, 0, -1.0])
FLEXPI_SEED = 0          # vlmrl.flexpi.server's env seed: where its envs put the fixtures the Flex-π traces saw          # no arm motion; the gripper command is set per use


def native_env(suite: str, tid: int, seed: int = 0, render: bool = True, domain: str | None = None):
    """A LIBERO env without camera observations (``render``: with an offscreen renderer for ``render_cameras``; in the
    visual ``domain``), its instruction and the benchmark's start states."""
    import pathlib

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    from vlmrl.flexpi.libero_sim import instruction
    bench = benchmark.get_benchmark_dict()[suite]()
    task = bench.get_task(tid)
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = ControlEnv(bddl_file_name=str(bddl), use_camera_obs=False, has_renderer=False,
                     has_offscreen_renderer=render, camera_depths=False, hard_reset=False,
                     camera_heights=256, camera_widths=256)
    env.seed(seed)
    text = instruction(suite, task.language, getattr(env, "language_instruction", task.language))
    if domain and render:
        from vlmrl.flexpi.domain import apply_domain
        apply_domain(env, domain)
    return env, text, bench.get_task_init_states(tid)


class Rows:
    """Records a ``NativeTrace`` from an env: ``row(obs)`` adds an observation (rendered unless the trace's frames come
    from elsewhere), ``step(a)`` executes a native action and adds a row after every ``BLOCK`` of them."""

    def __init__(self, env, trace, names, render: bool = True):
        self.env, self.trace, self.names, self.render = env, trace, names, render
        self.block, self.t, self.obs = [], 0, None

    def objects(self) -> np.ndarray:
        from vlmrl.flexpi.libero_sim import entity_pos
        out = np.full((2, 3), np.nan, np.float32)
        for i, n in enumerate(self.names):
            if n:
                try:
                    out[i] = np.asarray(entity_pos(self.env, n)) * 100.0
                except (KeyError, AttributeError):
                    pass
        return out

    def row(self, obs, frames=None):
        from vlmrl.wam.native import project_agentview, proprio, render_cameras
        hand, aa, fingers = proprio(obs)
        frames = frames if frames is not None else (render_cameras(self.env) if self.render else [np.zeros((1, 1, 3))] * 2)
        px = project_agentview(self.env, hand[None] / 100.0)[0]
        self.trace.add_row(frames, hand, px, aa, fingers, self.objects(), bool(self.env.env._check_success()), self.t)
        self.obs = obs

    def step(self, a, frames_fn=None):
        obs, _, _, _ = self.env.step(np.asarray(a, np.float64).tolist())
        self.block.append(np.asarray(a, np.float32))
        self.t += 1
        self.obs = obs
        if len(self.block) == BLOCK:
            self.trace.add_actions(self.block)
            self.block = []
            self.row(obs, frames_fn() if frames_fn else None)
        return obs

    def finish(self, grip: float):
        """Pad the last block with still actions (the gripper held as ``grip``) so the trace ends on a row."""
        while self.block:
            self.step(np.r_[STILL[:6], grip])


def setup(job):
    os.environ["MUJOCO_GL"] = "egl"
    if job.get("gpu") is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["MUJOCO_EGL_DEVICE_ID"] = str(job["gpu"])
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    from vlmrl.flexpi.runtime import add_paths
    add_paths(job["repo"], job["libero_root"])


def demos_of(hdf5_dir, suite, tid, demo_ids):
    import h5py

    from libero.libero import benchmark
    task = benchmark.get_benchmark_dict()[suite]().get_task(tid)
    path = os.path.join(hdf5_dir, suite, f"{task.name}_demo.hdf5")
    with h5py.File(path) as f:
        keys = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))
        return [(k, f["data"][keys[k]]["states"][:], f["data"][keys[k]]["actions"][:].astype(np.float32))
                for k in demo_ids if k < len(keys)]


# ----------------------------------------------------------------------------- sources

def run_demos(job):
    """A demonstration's recorded states every BLOCK steps, its actions between; the last row simulated."""
    from vlmrl.flexpi.libero_sim import close_env, restore
    from vlmrl.wam.native import NativeTrace
    env, text, _ = native_env(job["suite"], job["task_id"], job["seed"], domain=job.get("domain"))
    names = goal_entities(env)
    B, traces = BLOCK, []
    for k, states, acts in demos_of(job["hdf5_dir"], job["suite"], job["task_id"], job["demos"]):
        tr = NativeTrace(f"{job['suite']}:{job['task_id']}", text, "demo", {"policy_ok": 1, "demo": k, "start": 0})
        rec = Rows(env, tr, names)
        T = len(acts)
        last = (T - 1) // B * B                                  # the last recorded state on the block grid
        env.reset()
        for t in range(0, last + 1, B):
            rec.t = t
            rec.row(restore(env, states[t], grip=float(acts[t - 1, 6]) if t else None))
            if t < last:
                tr.add_actions(acts[t:t + B])
        rec.t = last                                              # from there the simulator plays the rest
        for a in acts[last:]:
            rec.step(a)
        rec.finish(float(acts[-1, 6]))
        traces.append(tr)
    close_env(env)
    return traces


def run_flexpi(job):
    """Flex-π traces: frames from the trace, goal objects from re-simulating its actions (no renderer). A trace is
    kept if the re-simulated hand and fingers stay within ``max_drift`` cm of the recorded ones at every frame."""
    from vlmrl.flexpi.libero_sim import close_env, restore, settle
    from vlmrl.wam.native import NativeTrace, downsample
    env, text, _ = native_env(job["suite"], job["task_id"], FLEXPI_SEED, render=False)   # the server's fixtures
    names = goal_entities(env)
    traces, drift = [], []
    demos = {k: (s, a) for k, s, a in demos_of(job["hdf5_dir"], job["suite"], job["task_id"],
                                               sorted({int(np.load(p)["demo"]) for p in job["traces"]}))}
    rot = lambda im: downsample(np.ascontiguousarray(im[:, ::-1]))          # 180-degree dataset frames -> upright
    for p in job["traces"]:
        with np.load(p) as f:                                    # each array read once (an npz member is
            z = {k: f[k] if k in f.files else 0 for k in ("kind", "demo", "t", "frame_t", "state", "action",
                                                           "instruction")}                   # re-read
            z["agentview"] = np.stack([rot(x) for x in f["agentview"]])                              # per access)
            z["wrist"] = np.stack([rot(x) for x in f["wrist"]])
        kind, k = str(z["kind"]), int(z["demo"])
        states, acts = demos[k]
        env.reset()
        t0 = min(int(z["t"]), len(states) - 1) if kind == "branch" else 0      # as the server clamps it
        if t0 > 0:                                               # a recorded demonstration state, fingers as commanded
            obs = restore(env, states[t0], grip=float(acts[t0 - 1, 6]))
        else:                                                    # the demonstration's initial scene
            obs = settle(env, restore(env, states[0], grip=-1.0), 10)
        frame_at = {int(t): i for i, t in enumerate(z["frame_t"])}
        rec_state = z["state"]
        tr = NativeTrace(f"{job['suite']}:{job['task_id']}", str(z["instruction"]) or text, f"flexpi_{kind}",
                         {"policy_ok": 1, "demo": k, "start": t0})
        rec = Rows(env, tr, names, render=False)
        frames = lambda t: [z["agentview"][frame_at[t]], z["wrist"][frame_at[t]]]

        def err(o, t):
            r = rec_state[frame_at[t]]
            return 100.0 * max(np.linalg.norm(np.asarray(o["robot0_eef_pos"]) - r[:3]),
                               np.abs(np.asarray(o["robot0_gripper_qpos"]) - r[6:8]).max())
        ok = 0 in frame_at
        if not ok:
            continue
        e = [err(obs, 0)]
        rec.row(obs, frames(0))
        for a in z["action"]:
            if len(rec.block) == BLOCK - 1 and rec.t + 1 not in frame_at:
                break                                            # a block without a recorded frame after it
            obs = rec.step(a, frames_fn=lambda: frames(rec.t))
            if not rec.block:
                e.append(err(obs, rec.t))
        rec.block = []                                           # a partial last block: dropped
        d = float(max(e))
        drift.append((kind, d))
        if d <= job["max_drift"] and len(tr) >= 2:
            traces.append(tr)
    close_env(env)
    return traces, drift


def run_branch(job):
    """Perturbed branches from demonstration states (world-model data)."""
    from vlmrl.flexpi.libero_sim import Mover, close_env, eef, restore
    from vlmrl.wam.native import NativeTrace
    rng = np.random.default_rng(job["seed"])
    env, text, _ = native_env(job["suite"], job["task_id"], job["seed"], domain=job.get("domain"))
    names = goal_entities(env)
    B, L, traces = BLOCK, job["branch_steps"], []
    for k, states, acts in demos_of(job["hdf5_dir"], job["suite"], job["task_id"], job["demos"]):
        T = len(acts)
        for _ in range(job["branches"]):
            t0 = int(rng.integers(0, max(1, (T - 8) // B))) * B
            kind = str(rng.choice(["noised", "random", "straight"], p=[0.4, 0.3, 0.3]))
            env.reset()
            obs = restore(env, states[t0], grip=float(acts[t0 - 1, 6]) if t0 > 0 else None)
            grip = float(acts[t0 - 1, 6]) if t0 > 0 else -1.0
            noise = float(rng.uniform(0.05, 0.4)) if kind == "noised" else -1.0
            tr = NativeTrace(f"{job['suite']}:{job['task_id']}", text, kind,
                             {"policy_ok": 0, "demo": k, "start": t0, "noise": noise})
            rec = Rows(env, tr, names)
            rec.t = t0
            rec.row(obs)
            if kind == "noised":
                flip = int(rng.integers(L)) if rng.random() < 0.2 else -1
                for i in range(L):
                    a = acts[min(t0 + i, T - 1)].copy()
                    a[:6] = np.clip(a[:6] + rng.normal(0, noise, 6), -1, 1)
                    if i >= flip >= 0:
                        a[6] = -a[6]
                    obs = rec.step(a)
            elif kind == "random":
                while rec.t < t0 + L:
                    d = rng.normal(size=3)
                    v = d / max(np.linalg.norm(d), 1e-8) * rng.uniform(0, 1)
                    if rng.random() < 0.3:
                        grip = -grip
                    for _ in range(2 * B):
                        a = np.r_[np.clip(v + rng.normal(0, 0.1, 3), -1, 1), rng.normal(0, 0.05, 3), grip]
                        obs = rec.step(a)
            else:
                mover = Mover(env, text, "straight", max_steps=L)
                mover.grip = grip
                mover._step = lambda a: rec.step(a)
                while rec.t < t0 + L:
                    d = rng.normal(size=3) * [1, 1, 0.6]
                    target = eef(obs) + d / max(np.linalg.norm(d), 1e-8) * rng.uniform(0.02, 0.15)
                    g = float(rng.choice([-1.0, 1.0])) if rng.random() < 0.4 else None
                    mover.max_steps = max(1, t0 + L - rec.t)
                    obs = mover.move(obs, target, g).obs
                grip = mover.grip
            rec.finish(grip)
            traces.append(tr)
    close_env(env)
    return traces


def run_play(job):
    """Task-agnostic play from demonstrations' initial scenes (world-model data)."""
    from types import SimpleNamespace as NS

    from vlmrl.flexpi.libero_sim import Mover, close_env, eef, objects, restore, settle
    from vlmrl.flexpi.server import VLM_TO_WORLD
    from vlmrl.wam.data import PlayPolicy
    from vlmrl.wam.native import NativeTrace
    rng = np.random.default_rng(job["seed"])
    env, text, _ = native_env(job["suite"], job["task_id"], job["seed"], domain=job.get("domain"))
    names = goal_entities(env)
    traces = []
    for k, states, acts in demos_of(job["hdf5_dir"], job["suite"], job["task_id"], job["demos"]):
        env.reset()
        obs = settle(env, restore(env, states[0]), 10)
        scene = sorted(objects(obs))
        if not scene:
            continue
        name = str(rng.choice(scene))
        tr = NativeTrace(f"{job['suite']}:{job['task_id']}", text, "play", {"policy_ok": 0, "demo": k, "start": 0})
        rec = Rows(env, tr, names)
        rec.row(obs)
        mover = Mover(env, text, "straight", max_steps=48)
        mover._step = lambda a: rec.step(a)
        play = PlayPolicy(rng, max_delta=15.0)
        for _ in range(job["play_moves"]):
            off = VLM_TO_WORLD.T @ (objects(obs)[name] - eef(obs)) * 100.0
            m = play.act(NS(extras={"object_offset": off}))
            g = None if abs(m[3]) < 1e-6 else (1.0 if m[3] < 0 else -1.0)
            obs = mover.move(obs, eef(obs) + VLM_TO_WORLD @ m[:3] / 100.0, g).obs
            if rec.t >= job["play_steps"]:
                break
        rec.finish(mover.grip)
        traces.append(tr)
    close_env(env)
    return traces


def run_wammoves(job):
    """Counterfactual moves executed by the WAM itself (world-model and value data): from a demonstration state, each
    of the probe's commands (``libero_wam_probe.MOVES``: the waypoint expert's next move, turned 90 / 180 degrees,
    half / one and a half its length, random, the other grip) executed by the WAM trust-steered (``--wam``: the chunks
    imagination has to predict), then LIBERO's straight-line controller finishing the task along the demonstration's
    remaining waypoints (at most ``--finish-moves``), all recorded. A trace's success (and when) is the probe's truth
    for its command, and the value head's label."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import h5py
    from libero.libero import benchmark
    from libero_wam_collect import Expert
    from libero_wam_probe import MOVES, perturb

    from vlmrl.flexpi.libero_sim import Mover, close_env, eef, restore, snapshot, waypoints
    from vlmrl.flexpi.server import VLM_TO_WORLD, budget
    from vlmrl.wam.native import SIZE, NativeTrace
    from vlmrl.wam.native_wam import NativeWAMRuntime
    rng = np.random.default_rng(job["seed"])
    suite, tid = job["suite"], job["task_id"]
    rt = NativeWAMRuntime(job["wam"], policy_steps=10, seed=job["seed"])
    env, text, _ = native_env(suite, tid, job["seed"], domain=job.get("domain"))
    names = goal_entities(env)
    observe = rt.inputs_from_libero                     # no camera observations at every step: the WAM's frames
    render = lambda c: np.asarray(env.env.sim.render(width=2 * SIZE, height=2 * SIZE, camera_name=c))   # rendered
    rt.inputs_from_libero = lambda obs, e: observe({**obs, "agentview_image": render("agentview"),     # per chunk
                                                    "robot0_eye_in_hand_image": render("robot0_eye_in_hand")}, e)
    task = benchmark.get_benchmark_dict()[suite]().get_task(tid)
    with h5py.File(os.path.join(job["hdf5_dir"], suite, f"{task.name}_demo.hdf5")) as f:
        ks = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))
        demos = [(k, f["data"][ks[k]]["states"][:], f["data"][ks[k]]["obs/ee_pos"][:], f["data"][ks[k]]["actions"][:, 6])
                 for k in job["demos"] if k < len(ks)]
    to_world = lambda m, p: p + VLM_TO_WORLD @ m[:3] / 100.0
    libero_grip = lambda m: 0.0 if abs(m[3]) < 1e-6 else (1.0 if m[3] < 0 else -1.0)
    traces = []
    for _ in range(job["wam_states"]):
        k, states, ee, g = demos[int(rng.integers(len(demos)))]
        t = int(rng.integers(5, max(6, len(states) - 20)))
        env.reset()
        o0 = restore(env, states[t], grip=float(g[t - 1]))
        wps = [(p, q) for p, q, i in waypoints(ee, g, index=True) if i > t]
        grip0 = 1.0 if g[t - 1] > 0 else -1.0
        snap = snapshot(env)
        ref = Expert(wps).move(eef(o0), grip0)
        for mi, kind in enumerate(MOVES):
            mv = perturb(ref, kind, rng, job["max_delta"])
            o = restore(env, snap)
            tr = NativeTrace(f"{suite}:{tid}", text, "wam_move", {"policy_ok": 0, "demo": k, "start": t, "move": mi})
            rec = Rows(env, tr, names)
            rec.t = t
            rec.row(o)
            mover = Mover(env, text, "wamtrust", rt, max_steps=job["max_steps"])
            fin = Mover(env, text, "straight", max_steps=job["max_steps"])
            for m in (mover, fin):
                m._step = lambda a, m=m: (rec.step(a), setattr(m, "success", m.success or
                                                               bool(env.env._check_success())))[0]
            mover.grip = grip0
            r = mover.move(o, to_world(mv, eef(o)), libero_grip(mv) or None)
            tr.meta["move_end"] = rec.t
            ex = Expert(wps)
            ex.move(eef(o), grip0)                         # the command replaced the expert's first move
            o, steps, n, done = r.obs, r.steps, 1, bool(mover.success)
            fin.grip = mover.grip
            while not done and n < job["finish_moves"] + 1 and steps < budget(suite):
                e = ex.move(eef(o), fin.grip)
                rr = fin.move(o, to_world(np.r_[np.clip(e[:3], -job["max_delta"], job["max_delta"]), e[3]], eef(o)),
                              libero_grip(e) or None)
                o, steps, n, done = rr.obs, steps + rr.steps, n + 1, bool(fin.success)
            tr.meta["finish_moves"] = n if done else -1
            rec.finish(fin.grip)
            traces.append(tr)
    close_env(env)
    return traces


def trace_start(env, kind, states, acts, t0):
    """Reset ``env`` to where a trace of this kind started (as its source collected it); returns the observation."""
    from vlmrl.flexpi.libero_sim import restore, settle
    env.reset()
    if kind == "play" or (kind.startswith("flexpi_") and t0 == 0):
        return settle(env, restore(env, states[0], grip=-1.0 if kind.startswith("flexpi_") else None), 10)
    return restore(env, states[t0], grip=float(acts[t0 - 1, 6]) if t0 > 0 else None)


def run_rerender(job):
    """One source shard's traces re-rendered in ``job["domain"]``; returns (traces, drift)."""
    from vlmrl.flexpi.libero_sim import close_env, restore
    from vlmrl.wam.data import EpisodeData
    from vlmrl.wam.native import NativeTrace
    data = EpisodeData.load([job["source_path"]], images=False)
    st, ep = data.steps, data.steps["episode"]
    env, text, _ = native_env(job["suite"], job["task_id"], job["seed"], domain=job["domain"])
    names = goal_entities(env)
    demo_ids = sorted({int(d) for d in data.eps["demo"] if d >= 0})
    demos = {k: (sts, a) for k, sts, a in demos_of(job["hdf5_dir"], job["suite"], job["task_id"], demo_ids)}
    traces, drift = [], []
    for e in range(data.n_episodes):
        rows = np.nonzero(ep == e)[0]
        kind, k, t0 = str(data.eps["kind"][e]), int(data.eps["demo"][e]), int(data.eps["start"][e])
        states, acts = demos[k]
        tr = NativeTrace(str(data.eps["env_name"][e]), str(data.eps["instruction"][e]), kind,
                         {"policy_ok": int(data.eps["policy_ok"][e]), "demo": k, "start": t0,
                          "noise": float(data.eps["noise"][e])})
        rec = Rows(env, tr, names)
        err = []
        if kind == "demo":                                   # recorded states, then the simulated end (as collected)
            T = len(acts)
            last = (T - 1) // BLOCK * BLOCK
            env.reset()
            for i, r in enumerate(rows):
                t = int(st["t"][r])
                if t > last:
                    break
                rec.t = t
                rec.row(restore(env, states[t], grip=float(acts[t - 1, 6]) if t else None))
                if t < last:
                    tr.add_actions(st["actions"][r])
            rec.t = last
            for a in acts[last:]:
                rec.step(a)
            rec.finish(float(acts[-1, 6]))
        else:                                                # the stored actions replayed from the trace's start
            obs = trace_start(env, kind, states, acts, t0)
            rec.t = int(st["t"][rows[0]])
            rec.row(obs)
            for r in rows[:-1]:
                for a in st["actions"][r]:
                    obs = rec.step(a)
        n = min(len(tr), len(rows))
        err = np.linalg.norm(np.asarray(tr.rows["eef"][:n]) - st["eef"][rows[:n]], axis=1)
        d = float(err.max()) if n else np.inf
        if len(tr) != len(rows):
            d = np.inf
        drift.append((kind, d))
        if d <= job["max_drift"]:
            traces.append(tr)
    close_env(env)
    return traces, drift


def run_job(job):
    path = job["path"]
    if os.path.exists(path):
        return path, 0, 0, []
    setup(job)
    from vlmrl.flexpi.server import VLM_TO_WORLD
    from vlmrl.wam.native import save_native
    t0 = time.time()
    drift = []
    if job["source"] == "flexpi":
        traces, drift = run_flexpi(job)
    elif job["source"] == "rerender":
        traces, drift = run_rerender(job)
    else:
        traces = {"demos": run_demos, "branch": run_branch, "play": run_play, "wammoves": run_wammoves}[job["source"]](job)
    for t in traces:
        t.meta.setdefault("env_seed", job.get("env_seed", job["seed"]) if job["source"] != "rerender" else job["seed"])
    save_native(path, traces, np.asarray(VLM_TO_WORLD, np.float32))
    return path, len(traces), time.time() - t0, drift


def collection_jobs(source: str, a, demo_ids, common) -> list[dict]:
    """The jobs of a collection, in order (a job's index sets its env seed: ``rerender --like`` rebuilds them from
    the source collection's arguments to re-render each shard with the seed it was collected with)."""
    jobs = []
    if source == "flexpi":
        by_task: dict = {}
        for g in a.traces.split(","):
            for f in sorted(glob.glob(os.path.expanduser(g.strip()))):
                z = np.load(f)
                by_task.setdefault((str(z["suite"]), int(z["task_id"])), []).append(f)
        for (s, t), fs in sorted(by_task.items()):
            for i in range(0, len(fs), a.per_shard):
                jobs.append({**common, "suite": s, "task_id": t, "traces": fs[i:i + a.per_shard],
                             "path": os.path.join(a.out, f"{s}_{t:02d}_{i // a.per_shard:03d}.npz")})
    else:
        from vlmrl.envs.libero import parse_tasks
        for s, t in parse_tasks(a.tasks):
            for i in range(0, len(demo_ids), a.per_shard):
                jobs.append({**common, "suite": s, "task_id": t, "demos": demo_ids[i:i + a.per_shard],
                             "path": os.path.join(a.out, f"{s}_{t:02d}_{i // a.per_shard:03d}.npz")})
    return jobs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["demos", "flexpi", "branch", "play", "rerender", "wammoves"], required=True)
    p.add_argument("--domain", default=None, help="render in this visual domain (vlmrl.flexpi.domain: R)")
    p.add_argument("--from", dest="source_glob", default="", help="rerender: the native shards to re-render")
    p.add_argument("--like", default="demos", choices=["demos", "flexpi", "branch", "play"],
                   help="rerender: the source collection, whose other arguments (--tasks, --demos, --per-shard, "
                        "--traces, --seed) are repeated to give every shard the env seed it was collected with")
    p.add_argument("--repo", default=os.path.expanduser("~/projects/flexpi_dev/flex-pi"))
    p.add_argument("--libero-root", required=True)
    p.add_argument("--hdf5-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tasks", nargs="+", default=[])
    p.add_argument("--demos", default="0-44", help="demonstrations used (45-49 stay out for the probes)")
    p.add_argument("--per-shard", type=int, default=15, help="demonstrations (flexpi: traces) per shard")
    p.add_argument("--traces", default="", help="flexpi: comma-separated globs of the server's traces")
    p.add_argument("--max-drift", type=float, default=1.0, help="flexpi: cm")
    p.add_argument("--branches", type=int, default=2, help="branch: per demonstration")
    p.add_argument("--branch-steps", type=int, default=32)
    p.add_argument("--play-moves", type=int, default=12)
    p.add_argument("--play-steps", type=int, default=160)
    p.add_argument("--wam", default="", help="wammoves: the WAM checkpoint executing the commands")
    p.add_argument("--wam-states", type=int, default=6, help="wammoves: start states per shard (7 traces each)")
    p.add_argument("--finish-moves", type=int, default=15, help="wammoves: the finisher's moves at most")
    p.add_argument("--max-delta", type=float, default=15.0, help="wammoves: cm, the commands' length at most")
    p.add_argument("--max-steps", type=int, default=64, help="wammoves: simulator steps per move")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--gpus", default="0", help="renderers' GPUs (cycled); 'none' for the physics-only flexpi source")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    import re
    lo, _, hi = a.demos.partition("-")
    demo_ids = list(range(int(lo), int(hi or lo) + 1))
    gpus = [None] if a.gpus == "none" else [int(g) for g in a.gpus.split(",")]
    common = {"repo": a.repo, "libero_root": a.libero_root, "hdf5_dir": a.hdf5_dir, "source": a.source,
              "max_drift": a.max_drift, "branches": a.branches, "branch_steps": a.branch_steps,
              "play_moves": a.play_moves, "play_steps": a.play_steps, "domain": a.domain, "wam": a.wam,
              "wam_states": a.wam_states, "finish_moves": a.finish_moves, "max_delta": a.max_delta,
              "max_steps": a.max_steps}
    jobs = collection_jobs(a.source if a.source != "rerender" else a.like, a, demo_ids, common)
    for i, j in enumerate(jobs):
        j["seed"] = a.seed * 100003 + i            # the env's seed (it places the fixtures): kept by a re-render
        if j.get("traces") is not None:
            j["env_seed"] = FLEXPI_SEED            # Flex-π traces: the server's
    if a.source == "rerender":
        assert a.domain, "rerender needs --domain (S re-renders the source exactly)"
        seeds = {os.path.basename(j["path"]): j.get("env_seed", j["seed"]) for j in jobs}
        jobs = []
        for f in sorted(glob.glob(os.path.expanduser(a.source_glob))):
            if not f.endswith(".npz") or ".latents-" in f or f.endswith(".tmp.npz"):
                continue
            m = re.match(r"(.+)_(\d+)_\d+\.npz$", os.path.basename(f))
            jobs.append({**common, "suite": m.group(1), "task_id": int(m.group(2)), "source_path": f,
                         "seed": seeds[os.path.basename(f)], "path": os.path.join(a.out, os.path.basename(f))})
    for i, j in enumerate(jobs):
        j["gpu"] = gpus[i % len(gpus)]
    os.makedirs(a.out, exist_ok=True)
    t0, n, drifts = time.time(), 0, []
    with mp.get_context("spawn").Pool(min(a.workers, len(jobs)), maxtasksperchild=4) as pool:
        for k, (path, nt, sec, dr) in enumerate(pool.imap_unordered(run_job, jobs)):
            n += nt
            drifts += list(dr)
            print(f"[{k + 1}/{len(jobs)}] {os.path.basename(path)}: {nt} traces, {sec:.0f}s "
                  f"(total {n}, {time.time() - t0:.0f}s)", flush=True)
    for kind in sorted({k for k, _ in drifts}):
        d = np.asarray([x for k, x in drifts if k == kind])
        print(f"{a.source} {kind}: {len(d)} traces, re-simulation drift (cm) median {np.median(d):.3f}, 90% "
              f"{np.quantile(d, 0.9):.3f}, kept {(d <= a.max_drift).mean():.2f}", flush=True)


if __name__ == "__main__":
    main()
