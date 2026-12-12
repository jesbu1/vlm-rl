"""Metaworld (ML10 / ML45) as a benchmark of X-as-Policies (google-research/x-as-policies, package ``x_harness``).

A vision-language model writes policy code, ``class Program`` with ``set_task`` / ``get_action`` / ``update_step``
(x_harness/program/contract.py), and the code drives our Metaworld simulator (``vlmrl.envs.metaworld``) in closed loop
through a few primitives:

    {"control": "move", "xyz": [x, y, z], "gripper"?: g}    the hand to xyz with our waypoint controller
    {"control": "gripper", "value": g}                      g > 0 opens, g < 0 closes
    {"control": "policy", "instruction": s, "steps": n}     a base policy makes n moves (only when one is bound)
    {"control": "done"}

Positions are centimetres in the camera-aligned frame of ``MetaWorldVecEnv(action_frame="camera")``: +x right in the
corner camera's image, +y away from the camera along the table, +z up (origin: the world origin). Perception is
Metaworld's own observation, as in our turn-by-turn recipe (``object_text``, ``goal_text``): every observation has the
hand and the task's object(s) (``obs["tcp"]``, ``obs["scene_graph"]``); the first one also has the goal
(``obs["goal"]``), which the ML benchmarks otherwise hide. Nothing in here is specific to a task: the facts text,
contract and primitives are the same for all 50.

How a program runs: ``x_harness.harness.runner.run_episode`` with an ``x_harness.ProgramHost`` (a static audit of the
source, guarded builtins, a deadline on every call). ``run_program`` is one such episode from a start state; the
trainer's one-turn env (``vlmrl.envs.xap``) and ``scripts/xap_evolve.py`` run it in worker subprocesses
(``vlmrl.harness.runner``), so a crashing or hanging program cannot take the caller down.

The X-as-Policies side: ``MetaWorldBenchmark`` is an ``x_harness.Benchmark`` (registered as ``"metaworld"``), so the
harness's own tools work on it unchanged: ``x_harness.evaluate``, ``x_harness.EvolutionLoop`` (pre-test evolution on
training seeds only), ``x_harness.harness.context.build_context`` (what the code writer reads). Seeds: training seeds
(1000 and up) draw from the training tasks' training variations (``train_seeds`` benchmark seeds pooled, as our RL
does); test seeds (0-19) from the variations a held-out evaluation uses. Held-out tasks have no training seeds: they
are zero-shot.

Departures from the harness's conventions, all requested for this project: centimetres instead of metres (the frame
of our turn-by-turn interface), and object / goal positions from the simulator's observation instead of perception on
images (the harness's invariant 4 forbids that on its own benchmarks; Metaworld's observation has the object for every
task, and the goal is the one fact our recipe also states at the start).
"""
from __future__ import annotations

import json
import time

import numpy as np

import x_harness as xh
from x_harness.benchmarks.base import STATUS_ADAPTER, ActionContract, Benchmark, BenchmarkSpec, Episode
from x_harness.core.errors import ProgramError, SplitViolation
from x_harness.harness.runner import run_episode
from x_harness.program.host import AuditError, ProgramHost
from x_harness.tools.toolbox import ToolBox
from x_harness.tools.vision import Vision

from vlmrl.harness.runner import resolve

ROBOT = "sawyer"
BASE_CONTROLS = ("move", "gripper", "done")
POLICY_CONTROLS = ("move", "gripper", "policy", "done")
XYZ_BOUNDS = ((-200.0, 200.0), (-200.0, 200.0), (-50.0, 150.0))   # cm; the controller clips to the workspace itself
MOVE_MAX_STEPS = 150          # env steps one move may take (a 50 cm move takes about 60)
POLICY_MAX_MOVES = 15         # moves of the base policy per policy action
POLICY_MOVE_STEPS = 40        # env steps per base-policy move (as the turn-by-turn interface)
POLICY_MOVE_CM = 10.0         # longest base-policy move
# a move ends as "blocked" when the hand moved less than this (cm) over the controller's last 6 env steps. The
# turn-by-turn env's 0.05 lets a hand pressed into the table creep on for ~85 steps (a turn there caps at 40 steps)
BLOCKED_EPS_CM = 0.2          # 0.2: 55 steps; hand-written programs on 10 ML10 tasks succeed as often as at 0.05
TRAIN_SEEDS = tuple(range(1000, 1010))
TEST_SEEDS = tuple(range(20))
STATUS = {"reached": "reached", "blocked": "blocked", "steps": "step_cap", "success": "success",
          "path_limit": "step_limit"}
# how long a program may think (seconds): every call, and in total per episode
DEADLINES = {"load": 5.0, "set_task": 5.0, "get_action": 2.0, "update_step": 2.0}
EPISODE_BUDGET_S = 30.0

CONTRACTS = {False: ActionContract({ROBOT: BASE_CONTROLS}, XYZ_BOUNDS, max_policy_steps=POLICY_MAX_MOVES,
                                   instruction_optional=True),
             True: ActionContract({ROBOT: POLICY_CONTROLS}, XYZ_BOUNDS, max_policy_steps=POLICY_MAX_MOVES,
                                  instruction_optional=True)}

SPEC = BenchmarkSpec(
    name="metaworld", display_name="Metaworld ML10 / ML45", robot="Sawyer arm with a two-finger gripper",
    engine="MuJoCo (Metaworld 3.1)", cameras=(), depth="none (object positions from the simulator's observation)",
    controls=POLICY_CONTROLS, train_seeds=TRAIN_SEEDS, test_seeds=TEST_SEEDS, shipped_tasks=50, paper_tasks=0,
    status=STATUS_ADAPTER, requires=("metaworld", "mujoco"), setup="pip install -e .[metaworld,xap] (vlmrl)",
    example_tasks=("reach-v3", "push-v3", "drawer-open-v3"),
    notes="ML10 / ML45 splits; held-out tasks have no training seeds (zero-shot); positions in cm, camera-aligned.")

FACTS = """Robot: a Sawyer robot arm with a two-finger gripper above a table, simulated in MuJoCo (Metaworld). Every \
episode is one task; where the task's objects and goal are differs between episodes.

Frame and units: positions are [x, y, z] in centimetres, in one fixed frame aligned with the camera that looks at the \
table from a front corner: +x points to the right in that camera's image, +y away from the camera along the table, +z \
up. The table top is at about z = 0. The objects and goals of all tasks lie within about x from -80 to 0, y from 5 to \
90 and z from -2 to 45. The hand can reach a box that is diagonal in this frame: (x + y) / 1.414 from -50 to 50, \
(y - x) / 1.414 from 40 to 100, z from about 5 to 50 (lower in a few tasks); a target outside it is clipped to it, and \
the hand cannot pass through the table or solid parts of the scene.

The observation obs (a dict; numbers are floats):
- obs["tcp"]: {{"xyz": [x, y, z] of the hand (the point between the fingertips), "gripper_opening": from 1 (fully \
open) down to about 0.3 (closed, or closed on something), "gripper_command": the last gripper command, 1.0 open or \
-1.0 closed}}.
- obs["scene_graph"]: {{"objects": [{{"id": 0, "label": "object", "xyz": [x, y, z]}}, ...]}}: the task's object (the \
puck, block, ball, handle, button, lever, door or drawer handle, ... that the task acts on) at its current position, \
read from the simulator at every observation; a few tasks also list a second object, {{"id": 1, "label": "object2", \
...}}.
- obs["goal"]: {{"xyz": [x, y, z]}}: the task's goal: where the object (for a reaching task, the hand) must get to; \
for buttons, handles, levers, doors and drawers, where the part the hand acts on must end up. It is in the first \
observation only (the one set_task receives): keep it on self.
- obs["controls"]: the controls you may use; obs["remaining_steps"] and obs["env_step"]: env steps left and used.
No camera images are given and `vision` has no tools here: obs is all the perception there is.

Controls:
- {{"control": "move", "xyz": [x, y, z], "gripper": g}}: moves the hand straight toward xyz with a position controller \
(about 1 cm per env step, slowing down over the last 2 cm), holding gripper command g (1 open, -1 closed; leave \
"gripper" out to keep the current command). It ends when the hand is within 0.5 cm of xyz (status "reached"), when \
the hand stops moving because something blocks it ("blocked"), or after {move_steps} env steps ("step_cap").
- {{"control": "gripper", "value": g}}: g > 0 opens the gripper, g < 0 closes it, with the hand held where it is; the \
fingers need about 12 env steps. A closed gripper keeps squeezing until it is opened.
- {{"control": "done"}}: ends the episode at once. It then counts as a failure: an episode that succeeds has already \
ended by itself.{policy}
Positions in actions must be within x and y from -200 to 200 and z from -50 to 150, and gripper values within [-1, 1]; \
anything else is refused as an error of the program.

Ending: the episode ends by itself, as a success, the moment the task is done (the simulator checks after every env \
step); otherwise it ends after {max_steps} env steps, as a failure.

The outcome of an action (what update_step receives): {{"control", "status" ("reached", "blocked", "step_cap", \
"success" when the task got done during it, "step_limit" when the episode ran out of steps, "done"), "steps": the env \
steps it took, "env_step", "tcp_xyz": the hand after it, "gripper_opening", "success"}}.

Manipulation here: to pick something up, open the gripper, move above it, lower until the fingers are around it, close \
the gripper, then lift; to push, press, turn, open or close something, move the hand against it in the direction it \
has to move. Objects move only while the hand pushes or holds them."""

POLICY_FACTS = """
- {{"control": "policy", "instruction": text or None, "steps": n}} with an int n from 1 to {max_moves}: a learned \
visuomotor policy makes n moves under the instruction (None: the task's own instruction), each a hand move of at most \
{move_cm:g} cm with a gripper command, chosen from the camera image and the hand's state. {about} "steps" counts its \
moves, not env steps; it stops early when the episode ends."""

VISION_TEXT = ("`vision` has no perception tools on this benchmark: obs (obs[\"tcp\"], obs[\"scene_graph\"], the first "
               "obs[\"goal\"]) is all the perception there is. Do not call vision.")


def facts(policy_about: str | None = None, max_steps: int = 500, move_steps: int = MOVE_MAX_STEPS) -> str:
    """What the code writer is told about the robot, the frame, the observation, the controls and the outcome.
    ``policy_about``: one sentence on the bound base policy (None: no policy control)."""
    pol = "" if policy_about is None else POLICY_FACTS.format(max_moves=POLICY_MAX_MOVES, move_cm=POLICY_MOVE_CM,
                                                              about=policy_about.strip())
    return FACTS.format(move_steps=move_steps, max_steps=max_steps, policy=pol)


class MetaWorldVision(Vision):
    """``vision`` for Metaworld programs: no perception backend and no tools (the observation carries the scene
    graph). Every perception call is the program's error (a ValueError inside it), not an infrastructure fault."""

    def __init__(self):
        super().__init__(backend=None, toolbox=ToolBox(include_registered=False))

    def describe(self):
        return VISION_TEXT

    def _unavailable(self, *args, **kwargs):
        raise ValueError("vision has no perception on Metaworld: read obs['scene_graph'] and obs['goal']")

    detect = get_scene_graph = track = analyze_demo_video = depth = _unavailable


# ----------------------------------------------------------------------------- the optional base policy

class WAMPolicy:
    """The Metaworld world-action model's policy (``vlmrl.wam.adapter.MetaWorldWAM.predict_action``) as the base
    policy of the ``policy`` control: one move per call from the 224 crop of the corner camera and the low-dim state,
    with the WAM's own frame / move history, restarted at the first move of each policy action."""

    def __init__(self, checkpoint: str, device: str | None = None, policy_steps: int = 10, about: str = ""):
        from vlmrl.remote import local_copy
        from vlmrl.wam.adapter import MetaWorldWAM
        self.wam = MetaWorldWAM(local_copy(checkpoint), device=device, policy_steps=policy_steps,
                                max_delta=POLICY_MOVE_CM)
        self.about = about or ("It is a world-action model trained on scripted-expert demonstrations of "
                               f"{len(self.wam.tasks)} Metaworld tasks; it follows the task's instruction best.")
        self.state = None

    @staticmethod
    def _fields(image, state, extras, instruction=None):
        g = extras.get("goal_offset")
        return {"image": image, "state": np.asarray(state, np.float32)[:4],
                "object_offset": np.asarray(extras.get("object_offset"), np.float32),
                "goal_offset": None if g is None else np.asarray(g, np.float32), "instruction": instruction,
                "env_name": extras.get("env_name")}

    def start(self, image, state, extras, instruction):
        self.state = self.wam.init([self._fields(image, state, extras, instruction)])

    def act(self) -> np.ndarray:
        return np.asarray(self.wam.predict_action(self.state)[0], dtype=np.float64)

    def observe(self, move, image, state, extras):
        self.state = self.wam.observe(self.state, [np.asarray(move, np.float32)], [self._fields(image, state, extras)])


def make_base_policy(spec):
    """A base policy from a spec: None (none), an object with ``start`` / ``act`` / ``observe`` (used as is),
    ``{"kind": "wam", "checkpoint": ..., ...}`` (``WAMPolicy``) or ``{"factory": "module:fn", "kwargs": {...}}``."""
    if spec is None or hasattr(spec, "act"):
        return spec
    spec = dict(spec)
    if spec.pop("kind", None) == "wam":
        return WAMPolicy(**spec)
    return resolve(spec["factory"])(**spec.get("kwargs", {}))


def policy_about(spec) -> str | None:
    """The facts sentence of a base-policy spec (without building it), or None for no policy."""
    if spec is None:
        return None
    if hasattr(spec, "about"):
        return spec.about
    return dict(spec).get("about") or ("It is a world-action model trained on scripted-expert demonstrations of the "
                                       "training tasks; it follows the task's instruction best.")


# ----------------------------------------------------------------------------- the episode

def _r(v, nd=2):
    return None if v is None else [round(float(x), nd) for x in v]


class MetaWorldEpisode(Episode):
    """One Metaworld episode for policy code, on slot 0 of a ``MetaWorldVecEnv`` (``action_frame="camera"``,
    ``render=False``; any object with its ``reset`` / ``step`` / ``positions`` / ``path_length`` / ``max_path``
    works, e.g. a stand-in for tests). ``policy``: a base policy (``make_base_policy``) or None."""

    robot = ROBOT

    def __init__(self, vec, start_state: dict, *, instruction: str | None = None, policy=None,
                 move_max_steps: int = MOVE_MAX_STEPS):
        from vlmrl.envs.metaworld import task_text
        self.vec, self.start, self.policy = vec, dict(start_state), policy
        self.instruction = instruction or task_text(start_state["env_name"])
        self.move_max_steps = int(move_max_steps)
        self.contract = CONTRACTS[policy is not None]
        self.controls = POLICY_CONTROLS if policy is not None else BASE_CONTROLS
        self._obs = vec.reset([self.start])[0]
        self.budget = int(vec.max_path(0))
        self.success, self.done_called, self.actions = False, False, []
        self._grip = 1.0                                   # MetaWorldVecEnv starts with the gripper commanded open
        self.obj_dist0 = float(self._obs.extras.get("mw_obj_dist", 0.0))
        self.goal = vec.positions(0)["goal"]

    @property
    def steps(self):
        return int(self.vec.path_length(0))

    @property
    def over(self):
        return self.success or self.done_called or self.steps >= self.budget

    def describe(self):
        return facts(policy_about(self.policy), self.budget, self.move_max_steps)

    def observe(self):
        p = self.vec.positions(0)
        objects = [{"id": 0, "label": "object", "xyz": _r(p["object"])}]
        if p.get("object2") is not None:
            objects.append({"id": 1, "label": "object2", "xyz": _r(p["object2"])})
        obs = {"tcp": {"xyz": _r(p["hand"]), "gripper_opening": round(float(self._obs.state[3]), 3),
                       "gripper_command": self._grip},
               "scene_graph": {"objects": objects, "relations": []},
               "controls": list(self.controls), "remaining_steps": max(0, self.budget - self.steps),
               "env_step": self.steps}
        if not self.actions and self.goal is not None:      # the first observation only (what set_task receives)
            obs["goal"] = {"xyz": _r(self.goal)}
        return obs

    def _step(self, move, max_substeps: int):
        self.vec.max_substeps = int(max_substeps)
        res = self.vec.step([0], [np.asarray(move, dtype=np.float64)])[0]
        self._obs = res.obs
        self.success = self.success or bool(res.info.get("success"))
        return res

    def execute(self, action):
        a = self.contract.validate(action, ROBOT)          # ProgramError when the program breaks the contract
        control, start = a["control"], self.steps
        status = "done"
        if control == "done":
            self.done_called = True
        elif control == "move":
            hand = np.asarray(self.vec.positions(0)["hand"], dtype=np.float64)
            g = float(a.get("gripper", 0.0))
            res = self._step(np.r_[np.asarray(a["xyz"]) - hand, g], self.move_max_steps)
            status = STATUS.get(res.info.get("stop"), str(res.info.get("stop")))
            if abs(g) > 1e-3:
                self._grip = 1.0 if g > 0 else -1.0
        elif control == "gripper":
            g = float(a["value"])
            res = self._step(np.r_[0.0, 0.0, 0.0, g], self.move_max_steps)
            status = STATUS.get(res.info.get("stop"), str(res.info.get("stop")))
            if abs(g) > 1e-3:
                self._grip = 1.0 if g > 0 else -1.0
        elif control == "policy":
            status = self._run_policy(a["instruction"] or self.instruction, a["steps"])
        if self.success:
            status = "success"
        elif self.steps >= self.budget and control != "done":
            status = "step_limit"
        p = self.vec.positions(0)
        outcome = {"control": control, "status": status, "steps": self.steps - start, "env_step": self.steps,
                   "tcp_xyz": _r(p["hand"]), "gripper_opening": round(float(self._obs.state[3]), 3),
                   "success": self.success}
        self.actions.append({"start_step": start, "action": {k: v for k, v in a.items() if k != "note" or v},
                             "outcome": outcome})
        return outcome

    def _run_policy(self, instruction: str, moves: int) -> str:
        frame = lambda: self.vec.frame_image(0)
        self.policy.start(frame(), self._obs.state, self._obs.extras, instruction)
        status = "reached"
        for i in range(moves):
            move = np.asarray(self.policy.act(), dtype=np.float64).reshape(-1)[:4]
            n = np.linalg.norm(move[:3])
            if n > POLICY_MOVE_CM:
                move[:3] *= POLICY_MOVE_CM / n
            res = self._step(move, POLICY_MOVE_STEPS)
            status = STATUS.get(res.info.get("stop"), str(res.info.get("stop")))
            if abs(move[3]) > 1e-3:
                self._grip = 1.0 if move[3] > 0 else -1.0
            if self.over:
                break
            if i + 1 < moves:
                self.policy.observe(move, frame(), self._obs.state, self._obs.extras)
        return status

    def progress(self) -> float:
        """1 on success, else how much of its start distance to the goal the task object covered, in [0, 1]."""
        if self.success:
            return 1.0
        d = float(self._obs.extras.get("mw_obj_dist", 0.0))
        return float(np.clip(1.0 - d / self.obj_dist0, 0.0, 1.0)) if self.obj_dist0 > 1e-9 else 0.0

    def diagnostics(self):
        super().diagnostics()                              # refuses on a test episode
        p = self.vec.positions(0)
        return {"task": self.start["env_name"], "seed": self.start.get("seed"), "success": self.success,
                "steps": self.steps, "progress": round(self.progress(), 4),
                "object_to_goal_cm": round(100.0 * float(self._obs.extras.get("mw_obj_dist", 0.0)), 2),
                "hand_xyz": _r(p["hand"], 1), "object_xyz": _r(p["object"], 1), "goal_xyz": _r(self.goal, 1),
                "actions": self.actions}

    def result(self, status: str, error: str | None, invalid: bool, seconds: float = 0.0) -> dict:
        """The episode's end as plain data (what a worker sends back): success, how it ended, Metaworld's final
        measures (``mw_progress``, ``mw_obj_dist``, the object / goal offsets, as ``MetaWorldVecEnv`` reports them),
        and the last actions."""
        ex = self._obs.extras
        return {"success": bool(self.success), "status": status, "invalid": bool(invalid), "program_error": error,
                "env_steps": self.steps, "n_actions": len(self.actions), "progress": self.progress(),
                "mw_progress": float(ex.get("mw_progress", 0.0)), "mw_obj_dist": float(ex.get("mw_obj_dist", 0.0)),
                "object_offset": ex.get("object_offset"), "goal_offset": ex.get("goal_offset"),
                "env_name": self.start["env_name"], "seconds": round(seconds, 3),
                "actions": [{"start_step": e["start_step"], "action": e["action"],
                             "status": e["outcome"]["status"], "tcp_xyz": e["outcome"]["tcp_xyz"]}
                            for e in self.actions[-12:]]}


# ----------------------------------------------------------------------------- the benchmark

def default_sim(benchmark: str = "ML10", seed: int = 0, gain: float = 0.5, move_max_steps: int = MOVE_MAX_STEPS,
                blocked_eps: float = BLOCKED_EPS_CM) -> dict:
    """The simulator spec of policy-code episodes: our ``MetaWorldVecEnv`` in the camera frame, no images rendered
    unless a base policy asks for one, moves of any length (``max_delta``), ``move_max_steps`` env steps per move."""
    return {"factory": "vlmrl.envs.metaworld:MetaWorldVecEnv",
            "kwargs": {"bench_name": benchmark, "seed": seed, "action_frame": "camera", "render": False,
                       "max_delta": 1000.0, "max_substeps": move_max_steps, "gain": gain, "blocked_eps": blocked_eps}}


class MetaWorldBenchmark(Benchmark):
    """Metaworld ML10 / ML45 for X-as-Policies' tools (``x_harness.evaluate``, ``EvolutionLoop``, ``build_context``).
    Episodes run in this process on one simulator (``sim``: a spec as ``default_sim``, or a ready object).
    ``policy``: a base-policy spec (``make_base_policy``), bound for the benchmark's lifetime, or None."""

    spec = SPEC

    def __init__(self, benchmark: str = "ML10", *, policy=None, allow_test: bool = False, test_log=None, seed: int = 0,
                 train_seeds: int = 10, sim=None, sampler: str = "vlmrl.envs.metaworld:TaskSampler",
                 move_max_steps: int = MOVE_MAX_STEPS, train_tasks=None):
        super().__init__(allow_test=allow_test, test_log=test_log)
        S = resolve(sampler) if isinstance(sampler, str) else sampler
        self.bench_name, self.move_max_steps = benchmark, int(move_max_steps)
        self.train_sampler = S(benchmark, "train", seed, n_seeds=train_seeds, tasks=train_tasks)
        self.train_eval_sampler = S(benchmark, "train", seed, tasks=train_tasks)
        self.test_sampler = S(benchmark, "test", seed)
        self.policy_spec = policy
        self.policy = policy                  # EvolutionLoop reads .policy: is a base policy bound?
        self._policy_obj = None
        self.sim = sim if sim is not None else default_sim(benchmark, seed, move_max_steps=move_max_steps)
        self._vec = None

    # ---- tasks and seeds
    def train_tasks(self):
        return list(self.train_sampler.env_names)

    def test_tasks(self):
        return [t for t in self.test_sampler.env_names if t not in self.train_sampler.env_names]

    def tasks(self):
        return self.train_tasks() + self.test_tasks()

    def start_state(self, task: str, seed: int) -> dict:
        """The start state of (task, seed). Training seeds: the training pool; test seeds: the training tasks' eval
        variations, or a held-out task's. A held-out task has no training episodes (SplitViolation)."""
        rng = np.random.default_rng(int(seed))
        if task in self.train_sampler.env_names:
            sampler = self.train_sampler if int(seed) in TRAIN_SEEDS else self.train_eval_sampler
        else:
            if int(seed) in TRAIN_SEEDS:
                raise SplitViolation(f"{task} is a held-out task: zero-shot only, it has no training episodes")
            sampler = self.test_sampler
        return sampler.sample(1, rng, task=task)[0]

    def vec(self):
        if self._vec is None:
            self._vec = resolve(self.sim["factory"])(**self.sim["kwargs"]) if isinstance(self.sim, dict) else self.sim
        return self._vec

    def base_policy(self):
        if self._policy_obj is None and self.policy_spec is not None:
            self._policy_obj = make_base_policy(self.policy_spec)
        return self._policy_obj

    def _episode(self, task, seed, **kw):
        return MetaWorldEpisode(self.vec(), self.start_state(task, seed), policy=self.base_policy(),
                                move_max_steps=self.move_max_steps)

    def episode_from_start(self, start_state: dict) -> MetaWorldEpisode:
        """An episode from an explicit start state (an eval set's), outside the seed tables."""
        return MetaWorldEpisode(self.vec(), start_state, policy=self.base_policy(), move_max_steps=self.move_max_steps)

    # ---- what the code writer reads
    def describe(self, task=None):
        return facts(policy_about(self.policy_spec), 500, self.move_max_steps)

    def make_vision(self, task=None):
        return MetaWorldVision()

    def task_instruction(self, task):
        from vlmrl.envs.metaworld import task_text
        return task_text(task)

    def max_policy_steps(self, task=None):
        return POLICY_MAX_MOVES if self.policy_spec is not None else None

    def close(self):
        if self._vec is not None and hasattr(self._vec, "close"):
            self._vec.close()
        self._vec = None


def make(**options):
    return MetaWorldBenchmark(**options)


xh.register_benchmark("metaworld", "vlmrl.harness.xap_metaworld:make", "vlmrl.harness.xap_metaworld:SPEC")


# ----------------------------------------------------------------------------- what the code writer is asked

SYSTEM = "You write control programs for robots. Follow the format you are asked for."   # EvolutionLoop's default


def write_prompt(benchmark: MetaWorldBenchmark, task: str, *, form: str = "freeform", skill_cards=None) -> str:
    """The request for a first program, as X-as-Policies' EvolutionLoop asks for its first draft: the harness's
    context (the program contract, allowed imports, the facts, vision, optional skill cards, the task) and its
    write request, joined into one text."""
    from x_harness.harness.context import build_context
    from x_harness.harness.evolution import WRITE_REQUEST
    return build_context(benchmark, task, form=form, skill_cards=skill_cards) + "\n\n" + WRITE_REQUEST


def check_program(text: str, form: str = "freeform") -> str | None:
    """The program in a reply (the last ```python block), if the harness's static audit accepts it; else None."""
    from x_harness.harness.context import extract_code
    from x_harness.program import forms
    from x_harness.program.contract import METHODS
    from x_harness.program.host import audit_source
    code = extract_code(text or "")
    if code is None:
        return None
    form = forms.canonical(form)
    problems = audit_source(code, methods=METHODS if form == "freeform" else None)
    if not problems and form != "freeform":
        problems = forms.form_problems(code, form)
    return None if problems else code


# ----------------------------------------------------------------------------- one episode of one program (workers)

_SIMS: dict = {}
_POLICIES: dict = {}


def _cached(cache: dict, spec, build):
    key = json.dumps(spec, sort_keys=True, default=str)
    if key not in cache:
        cache[key] = build(spec)
    return cache[key]


def run_program(job: dict) -> dict:
    """Run one program for one episode and return ``MetaWorldEpisode.result``. ``job``: ``{"start_state",
    "source", "sim": a spec as default_sim, "base_policy": a spec or None, "form", "deadlines",
    "episode_budget_s", "move_max_steps", "instruction"?}``. A program the audit refuses ends as status "refused"; a
    ProgramError (an exception, an overrun deadline, an action the contract refuses) as "program_error"; both are
    invalid. Infrastructure faults (the simulator) raise."""
    vec = _cached(_SIMS, job["sim"], lambda s: resolve(s["factory"])(**s["kwargs"]))
    pol = job.get("base_policy")
    policy = _cached(_POLICIES, pol, make_base_policy) if pol is not None else None
    ep = MetaWorldEpisode(vec, job["start_state"], instruction=job.get("instruction"), policy=policy,
                          move_max_steps=job.get("move_max_steps", MOVE_MAX_STEPS))
    t0 = time.monotonic()
    try:
        host = ProgramHost(job["source"], form=job.get("form", "freeform"),
                           deadlines=dict(DEADLINES, **(job.get("deadlines") or {})),
                           episode_budget_s=job.get("episode_budget_s", EPISODE_BUDGET_S))
    except AuditError as exc:
        return ep.result("refused", str(exc)[:2000], invalid=True)
    row = run_episode(host, ep, MetaWorldVision())
    invalid = row["status"] == "program_error" and not row["success"]
    return ep.result(row["status"], (row.get("program_error") or None) and str(row["program_error"])[:2000], invalid,
                     time.monotonic() - t0)


def report(res: dict) -> str:
    """A few lines on how a program's episode went (for transcripts)."""
    lines = [f"[episode] {res.get('status')} success={res.get('success')} env_steps={res.get('env_steps')} "
             f"actions={res.get('n_actions')} object_to_goal={100 * float(res.get('mw_obj_dist') or 0):.1f}cm "
             f"progress={float(res.get('progress') or 0):.2f}"]
    if res.get("program_error"):
        lines.append(f"[error] {res['program_error'][:600]}")
    for a in (res.get("actions") or [])[-6:]:
        lines.append(f"  step {a['start_step']}: {json.dumps(a['action'], default=str)[:160]} -> {a['status']} "
                     f"hand={a['tcp_xyz']}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- a local code writer for X-as-Policies

def local_vlm(model: str, base_url: str, *, chat_template_kwargs: dict | None = None, temperature: float | None = None,
              top_p: float | None = None, max_tokens: int = 4096, timeout: float = 900.0, **kw):
    """``x_harness``'s client for an OpenAI-compatible server (``make_vlm("local")``), for our vLLM servers: a
    message's text parts are joined with blank lines into one text (so the evolution's first-draft request is the
    trainer's prompt, ``write_prompt``, token for token), plus vLLM's ``chat_template_kwargs`` (e.g.
    ``{"enable_thinking": false}`` for Qwen3.5) and sampling settings."""
    from x_harness.harness.vlm import OpenAIClient

    class LocalChat(OpenAIClient):
        def request(self, messages, system, effort, max_tokens):
            url, headers, body = super().request(messages, system, effort, max_tokens)
            for m in body["messages"]:
                c = m.get("content")
                if isinstance(c, list) and all(p.get("type") == "text" for p in c):
                    m["content"] = "\n\n".join(p["text"] for p in c)
            if chat_template_kwargs:
                body["chat_template_kwargs"] = dict(chat_template_kwargs)
            if temperature is not None:
                body["temperature"] = float(temperature)
            if top_p is not None:
                body["top_p"] = float(top_p)
            return url, headers, body

    return LocalChat(model, base_url=base_url, api="chat", max_tokens=max_tokens, timeout=timeout, **kw)
