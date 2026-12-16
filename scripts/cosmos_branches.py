"""Counterfactual branch groups on LIBERO for probing a world model's action conditioning (Cosmos3-Edge:
``scripts/cosmos_probe.py``). Runs where LIBERO and robosuite are installed (Flex-π's environment), this repo on
``PYTHONPATH``.

A *group* is one simulator state and K different moves from it, each executed by LIBERO's straight-line controller
(``vlmrl.flexpi.libero_sim.Mover``'s: re-aimed at the target every step, no rotation; the gripper changes once the hand
is within 1 cm) for a fixed ``--steps`` native steps (44 = two 16-action Cosmos chunks at 15 fps), holding at the
target once there. Recorded per branch: every step's hand pose (position, quaternion), fingers, gripper command,
executed action and the positions of all scene objects; every ``--frame-every`` steps, the camera renders each
``--layouts`` layout needs (``vlmrl.cosmos.canvas``) at their slot sizes, and the projections of the hand and the
objects into them.

Moves (``--branches`` of them, in this order): the expert's next move, random (4-15 cm, any direction), the expert's
turned 60-180 degrees about the vertical, random, the expert's with the other grip, turned. The expert: for recorded
demonstration states, the waypoint expert along that demonstration (``libero_sim.expert_step``); for benchmark start
states (``--source init``, e.g. LIBERO-PRO's position swaps), the next scripted pick-and-place move from the BDDL goal
(``libero_sim.pick_place_moves``) after ``0-2`` of them have been executed.

    python scripts/cosmos_branches.py --repo <flex-pi> --libero-root <LIBERO-PRO> --hdf5-dir <hdf5> \\
        --split train --tasks libero_spatial:0-6 libero_object:0-6 --demos 45-49 --groups 4 --out <dir>
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

KINDS = ("expert", "random", "turn", "random", "grip", "turn", "random", "random")
# points on the robot's surface for image readouts (the grip site between the fingertips is often background)
ROBOT_BODIES = ("robot0_right_hand", "gripper0_leftfinger", "gripper0_rightfinger")


def parse_tasks(specs):
    out = []
    for s in specs:
        suite, ids = s.split(":")
        for part in ids.split(","):
            a, _, b = part.partition("-")
            out += [(suite, i) for i in range(int(a), int(b or a) + 1)]
    return out


def parse_range(s: str) -> list[int]:
    a, _, b = s.partition("-")
    return list(range(int(a), int(b or a) + 1))


def branch_move(kind: str, disp: np.ndarray, grip: float, rng) -> tuple[np.ndarray, float]:
    """A branch's (displacement m, grip) from the expert's."""
    d, g = np.array(disp, np.float64), float(grip)
    if kind == "random":
        u = rng.normal(size=3)
        d = u / np.linalg.norm(u) * rng.uniform(0.04, 0.15)
    elif kind == "turn":
        th = rng.uniform(np.pi / 3, np.pi) * rng.choice([-1, 1])
        c, s = np.cos(th), np.sin(th)
        d[:2] = [c * d[0] - s * d[1], s * d[0] + c * d[1]]
    elif kind == "grip":
        g = -g
    return d, g


def project(sim, camera: str, points: np.ndarray, w: int, h: int) -> np.ndarray:
    """World points (N, 3, m) -> (N, 2) (u, v) in [0, 1] of an upright ``w`` x ``h`` render of ``camera`` (u right,
    v down). MuJoCo's ``fovy`` is vertical; the horizontal extent follows the aspect ratio."""
    cid = sim.model.camera_name2id(camera)
    pos, rot = np.asarray(sim.data.cam_xpos[cid]), np.asarray(sim.data.cam_xmat[cid]).reshape(3, 3)
    f = 0.5 / np.tan(np.deg2rad(float(sim.model.cam_fovy[cid])) / 2)          # in frame heights
    c = (np.asarray(points, np.float64).reshape(-1, 3) - pos) @ rot              # x right, y up, -z forward
    z = np.maximum(-c[:, 2], 1e-6)
    return np.stack([0.5 + f * c[:, 0] / z * h / w, 0.5 - f * c[:, 1] / z], 1).astype(np.float32)


class Recorder:
    """One branch: per-step state, and renders every ``every`` steps."""

    def __init__(self, env, names, slots, every):
        self.env, self.names, self.slots, self.every = env, names, slots, every
        self.pos, self.quat, self.fingers, self.objects, self.actions, self.grip = [], [], [], [], [], []
        self.frames = {k: [] for k in slots}
        self.px = {k: [] for k in slots}
        self.robot, self.robot_px = [], {k: [] for k in slots}
        self.success = False


def _row(rec: Recorder, obs, t: int):
    from vlmrl.cosmos.data import encode_jpeg
    from vlmrl.flexpi.libero_sim import entity_pos
    sim = rec.env.env.sim
    rec.pos.append(np.asarray(obs["robot0_eef_pos"], np.float32))
    rec.quat.append(np.asarray(obs["robot0_eef_quat"], np.float32))
    rec.fingers.append(np.asarray(obs["robot0_gripper_qpos"], np.float32))
    objs = np.full((len(rec.names), 3), np.nan, np.float32)
    for i, n in enumerate(rec.names):
        try:
            objs[i] = entity_pos(rec.env, n)
        except (KeyError, AttributeError):
            pass
    rec.objects.append(objs)
    robot = np.stack([np.asarray(sim.data.body_xpos[sim.model.body_name2id(b)], np.float64) for b in ROBOT_BODIES])
    rec.robot.append(robot.astype(np.float32))
    if t % rec.every == 0:
        pts = np.concatenate([np.asarray(obs["robot0_eef_pos"], np.float64)[None], objs.astype(np.float64)])
        for key, (cam, w, h) in rec.slots.items():
            im = np.asarray(sim.render(width=w, height=h, camera_name=cam))[::-1]
            rec.frames[key].append(encode_jpeg(im))
            rec.px[key].append(project(sim, cam, np.nan_to_num(pts), w, h))
            rec.robot_px[key].append(project(sim, cam, robot, w, h))


def straight_action(d: np.ndarray, grip: float) -> np.ndarray:
    from vlmrl.flexpi.steer import GAIN, SPEED
    k = max(1.0, float(np.linalg.norm(d)) / SPEED)
    return np.r_[np.clip(d / GAIN / k, -1, 1), 0, 0, 0, grip]


def run_branch(env, snap, names, slots, every, target, grip0, grip1, steps, tol=0.01):
    """Restore ``snap``, drive to ``target`` with ``grip0`` until within ``tol``, then hold there with ``grip1``,
    ``steps`` native steps in all."""
    from vlmrl.flexpi.libero_sim import restore
    rec = Recorder(env, names, slots, every)
    obs = restore(env, snap)
    _row(rec, obs, 0)
    g, reached = grip0, False
    for t in range(steps):
        d = target - np.asarray(obs["robot0_eef_pos"], np.float64)
        if not reached and np.linalg.norm(d) < tol:
            reached, g = True, grip1
        a = straight_action(d, g)
        obs, _, done, _ = env.step(a.tolist())
        rec.success |= bool(done)
        rec.actions.append(a.astype(np.float32))
        rec.grip.append(np.float32(g))
        _row(rec, obs, t + 1)
    return rec


def make_env(suite: str, tid: int, seed: int = 0):
    import pathlib

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    from vlmrl.flexpi.libero_sim import instruction
    task = benchmark.get_benchmark_dict()[suite]().get_task(tid)
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = ControlEnv(bddl_file_name=str(bddl), use_camera_obs=False, has_renderer=False, has_offscreen_renderer=True,
                     camera_depths=False, hard_reset=False, camera_heights=256, camera_widths=256)
    env.seed(seed)
    text = instruction(suite, task.language, getattr(env, "language_instruction", task.language))
    return env, text, benchmark.get_benchmark_dict()[suite]().get_task_init_states(tid), task


def demo_arrays(hdf5_dir, suite, task, k):
    import h5py
    path = os.path.join(hdf5_dir, suite.split("_swap")[0], f"{task.name}_demo.hdf5")
    with h5py.File(path) as f:
        keys = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))
        d = f["data"][keys[k % len(keys)]]
        return d["states"][:], d["actions"][:].astype(np.float32), d["obs"]["ee_pos"][:].astype(np.float64)


def scene_objects(env) -> list[str]:
    """Every object of the scene (``objects_dict``) and fixture with a pose the BDDL goal could name."""
    names = list(getattr(env.env, "objects_dict", {}).keys())
    return [n for n in names if n in env.env.object_states_dict]


def setup(job):
    os.environ["MUJOCO_GL"] = "egl"
    if job.get("gpu") is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(job["gpu"])
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    from vlmrl.flexpi.runtime import add_paths
    add_paths(job["repo"], job["libero_root"])


def run_task(job) -> list[str]:
    setup(job)
    from vlmrl.cosmos.canvas import LAYOUTS
    from vlmrl.cosmos.data import save_group
    from vlmrl.flexpi.libero_sim import (close_env, expert_step, pick_place_goals, pick_place_moves, restore, settle,
                                         snapshot)
    rng = np.random.default_rng(job["seed"])
    suite, tid = job["suite"], job["task_id"]
    env, text, inits, task = make_env(suite, tid)
    names = scene_objects(env)
    goals = pick_place_goals(env)
    slots = {}
    for lay in job["layouts"]:
        for s in LAYOUTS[lay].slots:
            slots[f"{s.camera}_{s.w}x{s.h}"] = (s.camera, s.w, s.h)
    out = []
    for gi in range(job["groups"]):
        env.reset()
        if job["source"] == "demo":
            k = int(rng.choice(job["demos"]))
            states, acts, ee = demo_arrays(job["hdf5_dir"], suite, task, k)
            t0 = int(rng.integers(0, max(1, len(states) - 30)))
            obs = restore(env, states[t0], grip=float(acts[t0 - 1, 6]) if t0 else None)
            if t0 == 0:
                obs = settle(env, restore(env, states[0], grip=-1.0), 10)
            grip_now = float(acts[t0 - 1, 6]) if t0 else -1.0
            disp, g_exp, _ = expert_step(ee, acts[:, 6], t0)
            meta = {"demo": k, "t": t0}
        else:
            k = int(rng.integers(len(inits)))
            obs = settle(env, restore(env, inits[k], grip=-1.0), 10)
            moves = pick_place_moves(env)
            m = int(rng.integers(0, 3))
            grip_now = -1.0
            from vlmrl.flexpi.libero_sim import Mover
            mover = Mover(env, text, method="straight")
            mover.reset(-1.0)
            for target, g in moves[:m]:
                obs = mover.move(obs, np.asarray(target), g).obs
                grip_now = g
            target, g_exp = moves[m]
            disp = np.asarray(target) - np.asarray(obs["robot0_eef_pos"], np.float64)
            meta = {"demo": -1, "t": -1, "init": k, "scripted": m}
        snap = snapshot(env)
        start = np.asarray(obs["robot0_eef_pos"], np.float64)
        branches, kinds, targets, grips = [], [], [], []
        for j in range(job["branches"]):
            kind = KINDS[j % len(KINDS)]
            d, g = branch_move(kind, disp, g_exp, rng)
            rec = run_branch(env, snap, names, slots, job["frame_every"], start + d, grip_now, g, job["steps"])
            branches.append(rec)
            kinds.append(kind)
            targets.append(start + d)
            grips.append(g)
        name = f"{job['split']}_{suite}_{tid:02d}_{gi:03d}"
        path = os.path.join(job["out"], name + ".npz")
        save_group(path, branches, names=names, goal=goals[0] if goals else ("", ""), kinds=kinds, targets=targets,
                   grips=grips, slots=slots, frame_every=job["frame_every"],
                   meta=dict(meta, split=job["split"], suite=suite, task_id=tid, instruction=text, seed=job["seed"]))
        out.append(path)
        print(f"{name}: {', '.join(f'{k}{int(r.success)}' for k, r in zip(kinds, branches))}", flush=True)
    close_env(env)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--libero-root", required=True)
    p.add_argument("--hdf5-dir", default=None)
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--source", default="demo", choices=["demo", "init"])
    p.add_argument("--demos", default="45-49")
    p.add_argument("--groups", type=int, default=4, help="groups per task")
    p.add_argument("--branches", type=int, default=6)
    p.add_argument("--steps", type=int, default=44)
    p.add_argument("--frame-every", type=int, default=4)
    p.add_argument("--layouts", nargs="+", default=["droid", "third"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--gpus", default="0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    gpus = [int(g) for g in a.gpus.split(",")]
    jobs = [dict(repo=a.repo, libero_root=a.libero_root, hdf5_dir=a.hdf5_dir, suite=s, task_id=t, split=a.split,
                 source=a.source, demos=parse_range(a.demos), groups=a.groups, branches=a.branches, steps=a.steps,
                 frame_every=a.frame_every, layouts=a.layouts, seed=a.seed * 1000 + i, out=a.out,
                 gpu=gpus[i % len(gpus)]) for i, (s, t) in enumerate(parse_tasks(a.tasks))]
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        n = sum(len(r) for r in pool.imap_unordered(run_task, jobs))
    print(f"{n} groups in {time.time() - t0:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
