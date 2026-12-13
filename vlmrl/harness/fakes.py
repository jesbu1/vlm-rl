"""CPU stand-ins for Metaworld, for tests of the code-as-policy harness without a simulator.

``PointMassVecEnv`` has the observation fields of ``MetaWorldVecEnv(action_frame="camera")`` that the harness reads
(``Obs.state`` = hand cm + gripper opening; extras ``object_offset`` / ``goal_offset`` relative to the hand, ``path``,
``max_path``, ``mw_obj_dist`` in m, ``mw_progress``; ``StepResult.info["success"]`` / ``["stop"]``, ``truncated``) on a
point hand that carries the object while the gripper is closed on it. Tasks: ``pick-fake`` (object within 2 cm of the
goal) and ``reach-fake`` (hand within 2 cm of the goal); the variation index seeds the positions."""
from __future__ import annotations

import math

import numpy as np

from vlmrl.types import Obs, StepResult

FAKE_TEXT = {"pick-fake": "Pick up the puck and place it at the goal.", "reach-fake": "Move the hand to the goal position."}


class PointMassVecEnv:
    def __init__(self, benchmark: str = "FAKE", render: bool = False, max_delta: float = 10.0, image_size: int = 16,
                 **_):
        self.render, self.max_delta, self.image_size = render, max_delta, image_size
        self.slots: list[dict] = []

    def reset(self, start_states):
        self.slots = []
        for st in start_states:
            rng = np.random.default_rng(int(st.get("task", 0)))
            self.slots.append({"name": st["env_name"], "hand": np.array([0.0, 0.0, 20.0]),
                               "obj": np.array([rng.uniform(-10, 10), rng.uniform(10, 20), 1.0]),
                               "goal": np.array([rng.uniform(-10, 10), rng.uniform(25, 35), 8.0]),
                               "closed": False, "holding": False, "path": 0, "success": False})
        return [self._obs(k) for k in range(len(self.slots))]

    def _dist(self, s) -> float:
        ref = s["hand"] if s["name"] == "reach-fake" else s["obj"]
        return float(np.linalg.norm(ref - s["goal"]))

    def _obs(self, k, moved=None) -> Obs:
        s = self.slots[k]
        img = np.zeros((self.image_size, self.image_size, 3), np.uint8) + 40 * (s["path"] % 5) if self.render else None
        d = self._dist(s)
        return Obs(image=img, state=np.r_[s["hand"], 0.4 if s["closed"] else 1.0],
                   extras={"env_name": s["name"], "path": s["path"], "max_path": 500, "mw_obj_dist": d / 100.0,
                           "mw_progress": 10.0 / (1.0 + d), "object_offset": [round(float(v), 1) for v in s["obj"] - s["hand"]],
                           "goal_offset": [round(float(v), 1) for v in s["goal"] - s["hand"]],
                           **({"moved": moved} if moved is not None else {})})

    def step(self, ids, actions):
        out = []
        for k, a in zip(ids, actions):
            s, a = self.slots[k], np.asarray(a, dtype=float)
            delta = a[:3].copy()
            n = float(np.linalg.norm(delta))
            if n > self.max_delta:
                delta *= self.max_delta / n
            changed = False
            if abs(a[3]) > 1e-3:
                new = a[3] < 0
                changed, s["closed"] = new != s["closed"], new
                if changed and new and np.linalg.norm(s["hand"] - s["obj"]) < 2.0:
                    s["holding"] = True
                if not new:
                    s["holding"] = False
            steps = max(3, math.ceil(float(np.linalg.norm(delta)))) + (12 if changed else 0)
            start = s["hand"].copy()
            target = s["hand"] + delta
            stop = "reached"
            if target[2] < 0.0:                       # the table
                target[2], stop = 0.0, "blocked"
            if s["path"] + steps >= 500:
                frac = max(0.0, (500 - s["path"]) / steps)
                target = s["hand"] + frac * (target - s["hand"])
                steps, stop = 500 - s["path"], "path_limit"
            s["hand"] = target
            if s["holding"]:
                s["obj"] = s["hand"].copy()
            elif s["obj"][2] > 1.0:
                s["obj"][2] = 1.0                     # dropped
            s["path"] += steps
            success = self._dist(s) < 2.0
            truncated = not success and s["path"] >= 500
            out.append(StepResult(obs=self._obs(k, list(s["hand"] - start)), reward=float(success), terminated=success,
                                  truncated=truncated, info={"success": success, "stop": stop}))
        return out

    def to_frame(self, k, v):
        return np.asarray(v, dtype=float)

    def close(self):
        self.slots = []


class FakeSampler:
    """Start states over the fake tasks (as ``TaskSampler`` does over a Metaworld split)."""

    def __init__(self, benchmark: str = "FAKE", split: str = "train", **_):
        self.benchmark, self.split = benchmark, split
        self.env_names = sorted(FAKE_TEXT)
        self.weights = None

    def sample(self, n, rng):
        out = []
        for _ in range(n):
            name = self.env_names[int(rng.integers(len(self.env_names)))]
            out.append({"benchmark": self.benchmark, "split": self.split, "env_name": name, "task": int(rng.integers(50)),
                        "seed": int(rng.integers(2**31 - 1)), "instruction": FAKE_TEXT[name]})
        return out
