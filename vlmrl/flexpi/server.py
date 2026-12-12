"""Flex-π and LIBERO behind HTTP for the trainer (``vlmrl.envs.remote``). Runs in Flex-π's environment:

    PYTHONPATH=<this repo> python -m vlmrl.flexpi.server --repo <flex-pi> --ckpt <step_N.pt> --intrinsics <json> \\
        --hdf5-dir <LIBERO hdf5 demos> --port 8765

``/env/*``: the real LIBERO simulator as a ``VecEnv`` whose actions are the VLM's turn-level moves ``(dx, dy, dz cm,
grip)`` in the camera-aligned frame of ``vlmrl.envs.libero`` (+dx right in the image, +dy away from the camera, +dz
up; grip < 0 close, > 0 open, 0 keep). Each move is executed by Flex-π's steered chunks (``--method``, re-steered
every ``--replan`` steps; default ``trust``; ``straight`` = LIBERO's controller straight at the target), batched
across slots.
``/env/expert``: the move toward the slot's next demonstration waypoint (for behaviour cloning). Start states:
``{"suite", "task_id", "init": i}`` (the benchmark's i-th start state) or ``{"suite", "task_id", "demo": k}`` (the k-th
hdf5 demonstration's initial state; its waypoints are the expert).
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from vlmrl.flexpi.libero_sim import SUITE_STEPS, Mover, drive, eef, goal_positions, libero_task, retarget, settle, waypoints

# the VLM's move frame (vlmrl.envs.libero) -> LIBERO's world frame: the agentview camera looks along -x
VLM_TO_WORLD = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def vlm_image(obs, size: int = 256) -> np.ndarray:
    """The agentview frame upright and unmirrored (robosuite renders it upside down)."""
    img = np.ascontiguousarray(obs["agentview_image"][::-1])
    if img.shape[0] != size:
        from PIL import Image
        img = np.asarray(Image.fromarray(img).resize((size, size), Image.BILINEAR))
    return img


class Slot:
    """One episode: its env, the ``Mover`` executing its moves, the latest observation and the expert's waypoints."""

    def __init__(self, key, env, text, mover: Mover, budget: int):
        self.key, self.env, self.text, self.mover, self.budget = key, env, text, mover, budget
        self.obs, self.steps, self.moved, self.waypoints, self.wp, self.success = None, 0, np.zeros(3), [], 0, False


class LiberoServer:
    def __init__(self, fp, method: str = "trust", replan: int = 8, max_steps: int = 64, tol: float = 0.01,
                 grip_steps: int = 10, image_size: int = 256, hdf5_dir: str | None = None, max_delta: float = 15.0,
                 seed: int = 0):
        self.fp, self.method, self.replan, self.max_steps, self.tol = fp, method, replan, max_steps, tol
        self.grip_steps, self.image_size, self.hdf5_dir, self.max_delta, self.seed = grip_steps, image_size, hdf5_dir, max_delta, seed
        self.slots: list[Slot] = []
        self.pool: dict[tuple, list] = {}            # (suite, task) -> idle LIBERO envs
        self._inits: dict[tuple, np.ndarray] = {}
        self._demos: dict[tuple, list] = {}
        self.timing = {"moves": 0, "chunk_calls": 0, "sec": 0.0}

    # ------------------------------------------------------------------ helpers
    def _env(self, suite, task_id):
        idle = self.pool.setdefault((suite, task_id), [])
        if idle:
            env, text = idle.pop()
        else:
            env, text, inits = libero_task(suite, task_id, self.seed)
            self._inits[(suite, task_id)] = inits
        return env, text

    def _demo(self, suite, task_id, k):
        key = (suite, task_id)
        if key not in self._demos:
            import h5py
            from libero.libero import benchmark
            name = benchmark.get_benchmark_dict()[suite]().get_task(task_id).name
            with h5py.File(os.path.join(self.hdf5_dir, suite, f"{name}_demo.hdf5")) as f:
                ks = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))
                self._demos[key] = [(f["data"][d]["states"][0], f["data"][d]["obs/ee_pos"][:], f["data"][d]["actions"][:, 6])
                                    for d in ks]
        return self._demos[key][k % len(self._demos[key])]

    def _obs(self, s: Slot) -> dict:
        o = s.obs
        state = np.r_[eef(o) * 100.0, float(np.clip(o["robot0_gripper_qpos"][0] / 0.04, 0, 1))]
        return {"image": vlm_image(o, self.image_size), "state": state.astype(np.float32),
                "extras": {"moved": s.moved.astype(np.float32), "grip": s.mover.grip, "instruction": s.text,
                           "steps": s.steps}}

    # ------------------------------------------------------------------ routes
    def env_reset(self, msg):
        for s in self.slots:                                   # return the old slots' envs to the pool
            self.pool.setdefault(s.key, []).append((s.env, s.text))
        self.slots = []
        out = []
        for st in msg["start_states"]:
            suite, tid = st["suite"], int(st["task_id"])
            env, text = self._env(suite, tid)
            mover = Mover(env, text, self.method, self.fp, replan=self.replan, max_steps=self.max_steps, tol=self.tol,
                          grip_steps=self.grip_steps)
            s = Slot((suite, tid), env, text, mover, SUITE_STEPS.get("_".join(suite.split("_")[:2]), 400))
            env.reset()
            if st.get("demo") is not None:
                s0, ee, g = self._demo(suite, tid, int(st["demo"]))
                s.obs = settle(env, env.set_init_state(s0), 10)
                s.waypoints = waypoints(ee, g)
            else:
                inits = self._inits[(suite, tid)]
                s.obs = settle(env, env.set_init_state(inits[int(st.get("init", 0)) % len(inits)]), 30)
                if self.hdf5_dir and st.get("expert_demo") is not None:       # a demonstration retargeted here
                    s0, ee, g = self._demo(suite, tid, int(st["expert_demo"]))
                    probe, _ = self._env(suite, tid)
                    probe.reset()
                    probe.set_init_state(s0)
                    s.waypoints = retarget(waypoints(ee, g), goal_positions(probe), goal_positions(env))
                    self.pool[(suite, tid)].append((probe, text))
            self.slots.append(s)
            out.append(self._obs(s))
        return {"obs": out}

    def env_step(self, msg):
        t0 = time.time()
        ids, acts = [int(i) for i in msg["ids"]], np.asarray(msg["actions"], np.float64)
        gens = {}
        for k, a in zip(ids, acts):
            s = self.slots[k]
            move = np.clip(a[:3], -self.max_delta, self.max_delta) / 100.0
            grip = None if abs(a[3]) < 1e-6 else (1.0 if a[3] < 0 else -1.0)       # VLM: < 0 close; LIBERO: +1 close
            gens[k] = s.mover.move_gen(s.obs, eef(s.obs) + VLM_TO_WORLD @ move, grip)
        out = drive({k: self.slots[k].mover for k in gens}, gens)
        for k, r in out.items():
            s = self.slots[k]
            s.moved = VLM_TO_WORLD.T @ (eef(r.obs) - eef(s.obs)) * 100.0
            s.obs, s.steps = r.obs, s.steps + r.steps
        self.timing["moves"] += len(ids)
        self.timing["chunk_calls"] = sum(s.mover.calls for s in self.slots)
        self.timing["sec"] += time.time() - t0
        res = []
        for k in ids:
            s = self.slots[k]
            s.success = s.mover.success
            done = s.success or s.steps >= s.budget
            res.append({"obs": self._obs(s), "reward": float(s.success), "terminated": bool(done),
                        "info": {"success": bool(s.success), "steps": s.steps}})
        return {"results": res}

    def env_expert(self, msg):
        """The move (VLM frame, cm, grip) toward each slot's next waypoint, skipping waypoints already within 1 cm."""
        out = []
        for k in msg["ids"]:
            s = self.slots[int(k)]
            p = eef(s.obs)
            while s.wp < len(s.waypoints) - 1 and np.linalg.norm(s.waypoints[s.wp][0] - p) < 0.01 and \
                    s.waypoints[s.wp][1] == s.mover.grip:
                s.wp += 1
            if not s.waypoints:
                out.append(np.zeros(4))
                continue
            target, g = s.waypoints[min(s.wp, len(s.waypoints) - 1)]
            s.wp += 1
            move = VLM_TO_WORLD.T @ (np.asarray(target) - p) * 100.0
            out.append(np.r_[move, -1.0 if g > 0 else 1.0])
        return {"actions": np.stack(out)}

    def tasks(self, msg):
        """Instructions of ``(suite, task_id)`` tasks, keyed ``"suite:task_id"``."""
        from libero.libero import benchmark
        d = benchmark.get_benchmark_dict()
        return {"instructions": {f"{s}:{t}": d[s]().get_task(int(t)).language for s, t in msg["tasks"]}}

    def info(self, msg):
        return {"method": self.method, "replan": self.replan, "timing": self.timing, "slots": len(self.slots)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--intrinsics", required=True)
    p.add_argument("--libero-root", default=None)
    p.add_argument("--hdf5-dir", default=None)
    p.add_argument("--method", default="trust", help="trust | project | sdedit_project | guide | straight")
    p.add_argument("--replan", type=int, default=8)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    from vlmrl.envs.remote import serve
    from vlmrl.flexpi.runtime import FlexPi
    fp = FlexPi(a.repo, a.ckpt, intrinsics=a.intrinsics, steps=a.steps, libero_root=a.libero_root,
                load_model=a.method != "straight")
    srv = LiberoServer(fp, method=a.method, replan=a.replan, hdf5_dir=a.hdf5_dir)
    serve({"/env/reset": srv.env_reset, "/env/step": srv.env_step, "/env/expert": srv.env_expert, "/tasks": srv.tasks,
           "/info": srv.info}, a.port)


if __name__ == "__main__":
    main()
