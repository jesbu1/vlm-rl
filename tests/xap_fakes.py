"""Stand-ins for the X-as-Policies Metaworld tests (no Metaworld, no MuJoCo): a point-mass world with the subset of
``MetaWorldVecEnv`` that ``vlmrl.harness.xap_metaworld.MetaWorldEpisode`` uses, a ``TaskSampler`` look-alike, and job
functions for the worker-pool tests. Importable from worker subprocesses (the pool passes the parent's sys.path)."""
from __future__ import annotations

import os
import time

import numpy as np

from vlmrl.types import Obs, StepResult

TRAIN = ("pick-place-v3", "reach-v3")
TEST = ("push-v3",)


class FakeSampler:
    """``TaskSampler``'s interface: env_names, weights, sample(n, rng, task=None); 20 variations per task."""

    def __init__(self, bench_name, split, seed=0, n_seeds=1, exclude_cm=1.0, tasks=None):
        self.bench_name, self.split = bench_name, split
        names = TRAIN if split == "train" else TEST
        self.env_names = sorted(t for t in names if not tasks or t in tasks or t.removesuffix("-v3") in tasks)
        self.weights = None
        self.pool = None

    def sample(self, n, rng, task=None):
        out = []
        for _ in range(n):
            name = task or self.env_names[int(rng.integers(len(self.env_names)))]
            out.append({"benchmark": self.bench_name, "split": self.split, "env_name": name,
                        "task": int(rng.integers(20)), "seed": int(rng.integers(2**31 - 1))})
        return out


class PointWorld:
    """One slot: a hand that moves 1 cm per step toward its target, a gripper (closing on the object when the hand is
    within 2 cm of it carries it along), and a goal. reach-*: success when the hand is within 1.5 cm of the goal;
    other tasks: when the object is. 100 steps per episode. Positions are cm in one frame (no rotation)."""

    def __init__(self, bench_name="FAKE", seed=0, max_substeps=40, max_delta=1000.0, **kw):
        self.max_substeps, self.max_delta = max_substeps, max_delta
        self.limit = 100

    def reset(self, start_states):
        s = start_states[0]
        r = np.random.default_rng(1000 * TRAIN.index(s["env_name"]) + s["task"] if s["env_name"] in TRAIN
                                  else 7000 + s["task"])
        self.name = s["env_name"]
        self.hand = np.array([0.0, 0.0, 20.0])
        self.obj = np.r_[r.uniform(-15, 15, 2), 2.0]
        self.goal = np.r_[r.uniform(-15, 15, 2), 2.0 if self.name != "reach-v3" else 10.0]
        self.opening, self.closed, self.held, self.t, self.success = 1.0, False, False, 0, False
        return [self._obs()]

    def _dist(self):
        return float(np.linalg.norm((self.hand if self.name == "reach-v3" else self.obj) - self.goal))

    def _obs(self, extras=None):
        return Obs(state=np.r_[self.hand, self.opening],
                   extras={"env_name": self.name, "mw_progress": 10.0 / (1.0 + self._dist()),
                           "mw_obj_dist": self._dist() / 100.0, "object_offset": list(self.obj - self.hand),
                           "goal_offset": list(self.goal - self.hand), **(extras or {})})

    def step(self, ids, actions):
        a = np.asarray(actions[0], dtype=float)
        target = self.hand + a[:3]
        if abs(a[3]) > 1e-3:
            self.closed = a[3] < 0
            self.held = self.closed and np.linalg.norm(self.hand - self.obj) < 2.0
            self.opening = 0.3 if self.closed else 1.0
        stop = "steps"
        for i in range(self.max_substeps):
            if self.t >= self.limit:
                stop = "path_limit"
                break
            d = target - self.hand
            self.hand = self.hand + (d if np.linalg.norm(d) <= 1.0 else d / np.linalg.norm(d))
            self.hand[2] = max(self.hand[2], 1.0)
            if self.held:
                self.obj = self.hand.copy()
            self.t += 1
            if self._dist() < 1.5:
                self.success, stop = True, "success"
                break
            if np.linalg.norm(target - self.hand) < 0.5 and i >= 2:
                stop = "reached"
                break
        return [StepResult(obs=self._obs(), reward=float(self.success), terminated=self.success,
                           info={"success": self.success, "stop": stop})]

    def positions(self, k):
        return {"hand": list(self.hand), "object": list(self.obj), "object2": None, "goal": list(self.goal)}

    def path_length(self, k):
        return self.t

    def max_path(self, k):
        return self.limit

    def frame_image(self, k):
        return np.zeros((8, 8, 3), np.uint8)

    def close(self):
        pass


FAKE_SIM = {"factory": "xap_fakes:PointWorld", "kwargs": {}}
SAMPLER = "xap_fakes:FakeSampler"


class ScriptedPolicy:
    """A base policy that always moves 5 cm toward the goal it was started with (for the policy control)."""

    about = "It moves the hand toward the goal (a test stand-in)."

    def start(self, image, state, extras, instruction):
        self.goal = np.asarray(state[:3]) + np.asarray(extras["goal_offset"])
        self.hand = np.asarray(state[:3], dtype=float)
        self.calls = getattr(self, "calls", 0)

    def act(self):
        self.calls += 1
        d = self.goal - self.hand
        n = np.linalg.norm(d)
        return np.r_[d * min(1.0, 5.0 / max(n, 1e-9)), 0.0]

    def observe(self, move, image, state, extras):
        self.hand = np.asarray(state[:3], dtype=float)


def make_scripted_policy():
    return ScriptedPolicy()


# ---- programs
REACH = '''
class Program:
    def set_task(self, instruction, obs, vision):
        self.goal = obs["goal"]["xyz"]

    def get_action(self):
        return {"control": "move", "xyz": self.goal}

    def update_step(self, outcome, obs, vision):
        pass
'''

PICK_PLACE = '''
class Program:
    def set_task(self, instruction, obs, vision):
        self.goal = obs["goal"]["xyz"]
        self.obj = obs["scene_graph"]["objects"][0]["xyz"]
        self.plan = [{"control": "move", "xyz": [self.obj[0], self.obj[1], 12.0], "gripper": 1},
                     {"control": "move", "xyz": self.obj},
                     {"control": "gripper", "value": -1},
                     {"control": "move", "xyz": [self.obj[0], self.obj[1], 12.0]},
                     {"control": "move", "xyz": self.goal}]

    def get_action(self):
        return self.plan.pop(0) if self.plan else {"control": "done"}

    def update_step(self, outcome, obs, vision):
        pass
'''

# the same plan with Metaworld's heights: hover 10 cm over the object, grasp at its centre, carry over the goal
PICK_PLACE_MW = '''
class Program:
    def set_task(self, instruction, obs, vision):
        self.goal = obs["goal"]["xyz"]
        o = obs["scene_graph"]["objects"][0]["xyz"]
        self.plan = [{"control": "move", "xyz": [o[0], o[1], o[2] + 10], "gripper": 1},
                     {"control": "move", "xyz": [o[0], o[1], o[2] - 0.5]},
                     {"control": "gripper", "value": -1},
                     {"control": "move", "xyz": [o[0], o[1], o[2] + 10]},
                     {"control": "move", "xyz": [self.goal[0], self.goal[1], self.goal[2] + 10]},
                     {"control": "move", "xyz": self.goal}]

    def get_action(self):
        return self.plan.pop(0) if self.plan else {"control": "move", "xyz": self.goal}

    def update_step(self, outcome, obs, vision):
        pass
'''

RAISES = '''
class Program:
    def set_task(self, instruction, obs, vision):
        self.goal = obs["goal"]["xyz"]

    def get_action(self):
        return {"control": "move", "xyz": self.goal[5]}

    def update_step(self, outcome, obs, vision):
        pass
'''

LOOPS = '''
class Program:
    def set_task(self, instruction, obs, vision):
        pass

    def get_action(self):
        while True:
            pass

    def update_step(self, outcome, obs, vision):
        pass
'''

BAD_ACTION = '''
class Program:
    def set_task(self, instruction, obs, vision):
        pass

    def get_action(self):
        return {"control": "teleport", "xyz": [0, 0, 0]}

    def update_step(self, outcome, obs, vision):
        pass
'''

IMPORTS_OS = '''
import os

class Program:
    def set_task(self, instruction, obs, vision):
        pass

    def get_action(self):
        return {"control": "done"}

    def update_step(self, outcome, obs, vision):
        pass
'''

POLICY = '''
class Program:
    def set_task(self, instruction, obs, vision):
        pass

    def get_action(self):
        return {"control": "policy", "instruction": None, "steps": 10}

    def update_step(self, outcome, obs, vision):
        pass
'''


def reply(code: str) -> str:
    return "Plan: go there.\n```python\n" + code.strip("\n") + "\n```\n"


# ---- worker-pool job functions
def job_fn(job):
    kind = job["kind"]
    if kind == "ok":
        return job["x"] * 2
    if kind == "raise":
        raise ValueError("bad job")
    if kind == "sleep":
        time.sleep(job["s"])
        return "slept"
    if kind == "exit":
        os._exit(3)
    if kind == "print":
        print("noise on stdout")
        return "printed"
    if kind == "alloc":
        return len(bytearray(job["bytes"]))
    raise KeyError(kind)
