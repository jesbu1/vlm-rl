"""LIBERO in the simulator with turn-level moves (a hand target and the gripper) executed by Flex-π's steered chunks
or by a straight-line controller. Runs in Flex-π's environment (LIBERO, robosuite, mujoco 3.3.2).

A move is ``(target xyz in metres, grip)`` with grip -1 open, +1 close, None keep: the hand goes to the target with
the gripper as it was, then, if the grip changes, holds there while the fingers close or open (``grip_steps``).
``Mover`` executes moves with one of ``vlmrl.flexpi.steer.METHODS``: ``straight`` is LIBERO's OSC controller driven
straight at the target (re-aimed every step, no rotation); the others re-steer a Flex-π chunk every ``replan`` steps
on the remaining displacement; ``policy`` runs Flex-π's own chunks for the same number of steps (it ignores the
target: the reference for what the model would do anyway).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from vlmrl.flexpi.steer import GAIN, SPEED, Steer, steps_for

SUITE_STEPS = {"libero_spatial": 400, "libero_object": 400, "libero_goal": 400, "libero_10": 700, "libero_90": 700}
NOOP = np.array([0, 0, 0, 0, 0, 0, -1.0])


# LIBERO-PLUS's perturbation, appended to its task names (and so to the instructions LIBERO derives from them)
_PLUS_SUFFIX = re.compile(r" ((table|tb|light|add) \d+|level\d+ sample\d+|(language \d+ )?view( -?\d+){5} initstate -?\d+"
                          r"( noise \d+)?)$")


def instruction(suite: str, file_language: str, bddl_language: str) -> str:
    """The instruction a policy gets: the one LIBERO derives from the task's file name (what its evaluations use), less
    a LIBERO-PLUS perturbation suffix; for LIBERO-PRO's paraphrase suites (``*_lan``), the BDDL's, which holds the
    paraphrase (their file names keep the original). LIBERO-PLUS's language tasks already name the BDDL's."""
    if suite.endswith("_lan"):
        return bddl_language
    return _PLUS_SUFFIX.sub("", file_language)


def task_instruction(suite: str, task_id: int) -> str:
    """``instruction`` of a task without building its environment."""
    import pathlib
    from libero.libero import benchmark, get_libero_path
    task = benchmark.get_benchmark_dict()[suite]().get_task(int(task_id))
    bddl = task.language
    if suite.endswith("_lan"):
        from libero.libero.envs import bddl_utils
        f = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        bddl = bddl_utils.get_problem_info(str(f))["language_instruction"]
    return instruction(suite, task.language, bddl)


def libero_task(suite: str, task_id: int, seed: int = 0, resolution: int = 256, hard_reset: bool = True,
                domain: str | None = None):
    """(env, instruction, benchmark init states) for a LIBERO task, created as Flex-π's eval creates it (depth on).
    ``hard_reset=False`` keeps the simulator across resets (faster, and robosuite's hard reset leaks an EGL buffer each
    time, which matters over thousands of episodes). ``domain``: render it in a visual domain
    (``vlmrl.flexpi.domain``; None / "S": standard LIBERO)."""
    from libero.libero import benchmark
    bench = benchmark.get_benchmark_dict()[suite]()
    task = bench.get_task(task_id)
    if hard_reset:
        from experiments.libero.libero_utils import get_libero_env
        env, text = get_libero_env(task, resolution, seed, camera_depths=True)
    else:
        import pathlib
        from libero.libero import get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
        bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=resolution, camera_widths=resolution,
                                 camera_depths=True, hard_reset=False)
        env.seed(seed)
        text = task.language
    text = instruction(suite, text, getattr(env, "language_instruction", text))
    if domain:
        from vlmrl.flexpi.domain import apply_domain
        apply_domain(env, domain)
    return env, text, bench.get_task_init_states(task_id)


def eef(obs) -> np.ndarray:
    return np.asarray(obs["robot0_eef_pos"], np.float64)


def objects(obs) -> dict[str, np.ndarray]:
    """Positions of the scene's objects from the observation (robosuite's ``<name>_pos`` observables)."""
    return {k[:-4]: np.asarray(v, np.float64) for k, v in obs.items()
            if k.endswith("_pos") and not k.startswith("robot0") and "_to_" not in k and np.shape(v) == (3,)}


@dataclass
class MoveResult:
    obs: dict
    steps: int
    error: float                 # final hand-to-target distance (m)
    reached: bool
    success: bool                # the task's success flag went up during the move
    path: list = field(default_factory=list)


class Mover:
    def __init__(self, env, instruction: str, method: str = "project", fp=None, replan: int = 8, tol: float = 0.01,
                 max_steps: int = 64, grip_steps: int = 10, strength: float = 0.5, speed: float = SPEED,
                 radius: float = 0.03):
        """``radius``: the ``trust`` method's ball around each command (a move then ends within it)."""
        assert method == "straight" or fp is not None, "Flex-π methods need fp="
        self.env, self.text, self.method, self.fp = env, instruction, method, fp
        self.radius = radius
        tol = max(tol, radius) if method in ("trust", "wamtrust") else tol
        self.replan, self.tol, self.max_steps, self.grip_steps = replan, tol, max_steps, grip_steps
        self.strength, self.speed = strength, speed
        self.prompt = fp.prompt(instruction) if fp is not None else instruction
        self.grip = -1.0
        self.success = False
        self.calls = 0
        self._prev = None                # the WAM's history: (frames, chunk) of the last chunk executed
        self.record = None               # a list: every WAM chunk's (inputs, executed actions, hand after) appended

    def reset(self, grip: float = -1.0):
        self.grip, self.success, self.calls = grip, False, 0
        self._prev = None

    @property
    def wam(self) -> bool:
        """The native-chunk WAM executes the moves (``vlmrl.wam.native_wam.NativeWAMRuntime`` as ``fp``)."""
        return self.method.startswith("wam")

    @property
    def wam_grip_command(self) -> bool:
        """The WAM's learned steering takes the grip with the target (one phase); its trust / project steering moves
        first and sets the grip after, as Flex-π's methods do."""
        return self.method in ("wam", "wam2d", "wampolicy")

    def _step(self, a):
        obs, _, done, _ = self.env.step(np.asarray(a, np.float64).tolist())
        self.success |= bool(done)
        return obs

    def _straight(self, d, grip):
        k = max(1.0, np.linalg.norm(d) / self.speed)
        return np.r_[np.clip(d / GAIN / k, -1, 1), 0, 0, 0, grip]

    def _run(self, obs, target, grip, budget, until_reached=True):
        """Drive toward ``target`` with the gripper at ``grip`` for at most ``budget`` steps (a generator: yields
        chunk requests ``(inputs, prompt, disp, n, grip)``, receives chunks)."""
        steps, path = 0, []
        while steps < budget:
            d = target - eef(obs)
            if until_reached and np.linalg.norm(d) < self.tol:
                break
            if self.method == "straight":
                obs = self._step(self._straight(d, grip))
                steps += 1
                path.append(eef(obs))
                continue
            if self.wam:                                   # one whole chunk per request, steered by what remains
                inp = self.fp.inputs_from_libero(obs, self.env)
                chunk = yield ({**inp, "prev": self._prev}, self.prompt, d, self.fp.horizon, grip)
                run = np.asarray(chunk)[:budget - steps]
                for a in run:
                    obs = self._step(a)
                    steps += 1
                    path.append(eef(obs))
                self._prev, self._last_grip = (inp["frames"], np.asarray(chunk)), float(np.sign(run[-1][6]))
                if self.record is not None:
                    self.record.append((inp, np.asarray(run), eef(obs)))
                grip_ok = self._last_grip == grip or not self.wam_grip_command
                if until_reached and np.linalg.norm(target - eef(obs)) < self.tol and grip_ok:
                    break
                continue
            n = int(steps_for(np.linalg.norm(d), self.speed, self.fp.horizon))
            n = min(n, budget - steps) if not until_reached else n
            chunk = yield (self.fp.inputs_from_libero(obs, self.env), self.prompt, d, n, grip)
            for a in chunk[:min(n, self.replan, budget - steps)]:
                obs = self._step(a)
                steps += 1
                path.append(eef(obs))
        return obs, steps, path

    def move_gen(self, obs, target, grip=None):
        """``move`` as a generator of Flex-π chunk requests, so ``drive`` can batch many movers into one call."""
        target = np.asarray(target, np.float64)
        want = self.grip if grip is None else float(np.sign(grip) or self.grip)
        if self.wam and self.wam_grip_command:             # the grip is part of the WAM's learned command
            obs, steps, path = yield from self._run(obs, target, want, self.max_steps)
            self.grip = want
            err = float(np.linalg.norm(target - eef(obs)))
            return MoveResult(obs, steps, err, err < max(self.tol, 0.02), self.success, path)
        obs, steps, path = yield from self._run(obs, target, self.grip, self.max_steps)
        err = float(np.linalg.norm(target - eef(obs)))
        if want != self.grip:
            self.grip = want
            obs, s2, p2 = yield from self._run(obs, target, want, self.grip_steps, until_reached=False)
            steps, path = steps + s2, path + p2
        return MoveResult(obs, steps, err, err < max(self.tol, 0.02), self.success, path)

    def move(self, obs, target, grip=None) -> MoveResult:
        """Go to ``target`` (m, world frame) with the gripper as it is, then set ``grip`` (-1 open, +1 close)."""
        return drive({0: self}, {0: self.move_gen(obs, target, grip)})[0]

    def policy_steps(self, obs, n: int, replan: int = 10):
        """Flex-π's own policy for ``n`` steps (its standard eval loop: replan every ``replan``); the WAM's unsteered
        policy (``wam*`` methods) executes whole chunks with its history."""
        steps = 0
        while steps < n and not self.success:
            inp = self.fp.inputs_from_libero(obs, self.env)
            if self.wam:
                inp = {**inp, "prev": self._prev}
            chunk = self.fp.chunks([inp], [self.prompt])[0]
            self.calls += 1
            if self.wam:
                self._prev, replan = (inp["frames"], np.asarray(chunk)), len(chunk)
            for a in chunk[:min(replan, n - steps)]:
                obs = self._step(a)
                steps += 1
                if self.success:
                    break
        return obs, steps


def drive(movers: dict, gens: dict) -> dict:
    """Run ``Mover.move_gen`` generators to completion, answering their chunk requests with one batched Flex-π call
    per round (all movers share a method). Returns ``{key: MoveResult}``."""
    reqs, out = {}, {}

    def advance(k, value=None):
        try:
            reqs[k] = gens[k].send(value)
        except StopIteration as e:
            reqs.pop(k, None)
            out[k] = e.value

    for k in gens:
        advance(k)
    while reqs:
        ks = list(reqs)
        m = movers[ks[0]]
        r = [reqs[k] for k in ks]
        steer = None if m.method in ("policy", "wampolicy") else Steer(
            disp=np.stack([x[2] for x in r]), n=np.array([x[3] for x in r]), grip=np.array([x[4] for x in r]),
            method=m.method, strength=m.strength, seg=m.replan, radius=m.radius)
        chunks = m.fp.chunks([x[0] for x in r], [x[1] for x in r], steer)
        for k, c in zip(ks, chunks):
            movers[k].calls += 1
            advance(k, c)
    return out


def make_current(env):
    """Make ``env``'s offscreen GL context current. robosuite renders into whichever context is current, so with
    several envs in one process every env but the last one created draws into the wrong one (garbled frames: another
    scene's meshes from a misplaced camera)."""
    ctx = getattr(env.env.sim, "_render_context_offscreen", None)
    if ctx is not None:
        ctx.gl_ctx.make_current()
    return env


def close_env(env):
    """Close an env with its own GL context current, and collect it there: MuJoCo frees an env's GL objects in
    whichever context is current, so closing one while another env's context is current corrupts that env's renders."""
    import gc
    make_current(env)
    env.close()
    del env
    gc.collect()


def snapshot(env) -> dict:
    """The simulator state plus what robosuite keeps outside it: each gripper's accumulated command (the fingers'
    target moves 0.01 per substep toward the commanded side), without which a branch restored after another one
    starts with the other's fingers (a held object is dropped)."""
    return {"sim": env.get_sim_state(), "grip": [np.array(r.gripper.current_action) for r in env.env.robots]}


def restore(env, state, grip: float | None = None) -> dict:
    """Set the simulator to a saved state (``snapshot``, or a bare simulator state such as a demonstration's) for
    another branch from it; robosuite's step counter is reset too (it refuses to step past its horizon). A bare state
    leaves the grippers' accumulated commands as they were, unless ``grip`` (the last commanded grip, LIBERO's sign:
    +1 close) sets them as after holding that command."""
    env.env.timestep, env.env.done = 0, False
    if isinstance(state, dict):
        obs = env.set_init_state(state["sim"])
        for r, g in zip(env.env.robots, state["grip"]):
            r.gripper.current_action = np.array(g)
        return obs
    obs = env.set_init_state(state)
    if grip is not None:
        for r in env.env.robots:
            for _ in range(int(2.0 / r.gripper.speed) + 1):
                r.gripper.format_action(np.array([1.0 if grip > 0 else -1.0]))
    return obs


def settle(env, obs, steps: int = 10):
    for _ in range(steps):
        obs, _, _, _ = env.step(NOOP.tolist())
    return obs


def waypoints(ee: np.ndarray, grip: np.ndarray, tol: float = 0.02, index: bool = False) -> list[tuple]:
    """A demonstration's hand path (T, 3) and gripper commands (T,) as a few moves: the path within each constant-grip
    segment simplified (Ramer-Douglas-Peucker, ``tol`` m), each segment's points with that segment's grip; where the
    command flips, a move to the flip point with the new grip. ``index``: ``(position, grip, step)`` triples, ``step``
    the demonstration's step at the waypoint."""
    g = np.where(np.asarray(grip) > 0, 1.0, -1.0)
    cuts = [0] + [t for t in range(1, len(g)) if g[t] != g[t - 1]] + [len(g)]
    out: list[tuple] = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        seg = ee[a:b]
        keep = _rdp(seg, tol)
        for i in keep[1:]:
            out.append((seg[i], g[a], a + i))
        if b < len(g):
            out.append((ee[b], g[b], b))
    return out if index else [(p, q) for p, q, _ in out]


def expert_step(ee: np.ndarray, grip: np.ndarray, t: int, max_move: float = 0.15, tol: float = 0.02):
    """At step ``t`` of a demonstration, the waypoint expert's move (as ``bc_steps``' expert, from the demonstration's
    own hand position): ``(displacement m, grip, step)`` to its next waypoint, or along the path to the first point
    ``max_move`` away when that waypoint is farther; ``step``: when the demonstration got there."""
    wps = waypoints(ee, grip, tol, index=True)
    nxt = next(((p, g, i) for p, g, i in wps if i > t), (ee[-1], wps[-1][1] if wps else -1.0, len(ee) - 1))
    p, g, i = nxt
    far = np.nonzero(np.linalg.norm(ee[t:i + 1] - ee[t], axis=1) > max_move)[0]
    if len(far):
        i = t + int(far[0])
        p = ee[i]
    return np.asarray(p - ee[t], np.float64), float(g), int(i)


def demo_plan(ee: np.ndarray, grip: np.ndarray, max_move: float = 0.15, tol: float = 0.02) -> list[tuple]:
    """The waypoint expert's turns along a recorded demonstration (``expert_step`` from each turn's arrival):
    ``[(t, displacement m, grip, t_next)]``: turn k starts at step ``t`` (the demonstration's state there) and moves
    to where the demonstration is at ``t_next``, where the next turn starts; the last turn ends at the demonstration's
    end. Mid-training transcripts from recorded states (``scripts/midtrain_collect.py --source demos``) render each
    turn's start state."""
    out, t, T = [], 0, len(ee)
    while t < T - 1:
        _, g, i = expert_step(ee, grip, t, np.inf, tol)          # the next waypoint
        far = np.nonzero(np.linalg.norm(ee[t:i + 1] - ee[t], axis=1) > max_move)[0]
        if len(far):                                              # beyond reach: the last point within it
            i = t + max(1, int(far[0]) - 1)
        if i <= t:
            break
        out.append((t, np.asarray(ee[i] - ee[t], np.float64), g, i))
        t = i
    return out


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


def pick_place_goals(env) -> list[tuple[str, str]]:
    """The task's ``(On|In obj target)`` goal predicates from its BDDL problem (other predicates are skipped)."""
    goal = env.env.parsed_problem["goal_state"]
    return [(g[1], g[2]) for g in goal if len(g) == 3 and str(g[0]).lower() in ("on", "in")]


def entity_pos(env, name: str) -> np.ndarray:
    return np.array(env.env.object_states_dict[name].get_geom_state()["pos"], np.float64)


def pick_place_moves(env, lift: float = 0.15, above: float = 0.10, place: float = 0.08,
                     grasp_below_top: float = 0.02) -> list[tuple[np.ndarray, float]]:
    """A scripted intent from simulator positions, for every pick-and-place goal of the task: above the object, down
    to grasp height (``grasp_below_top`` under the object's top) and close, lift, over the target, lower to ``place``
    above it and open, lift. No per-task code: objects and targets come from the BDDL goal."""
    moves = []
    for obj, tgt in pick_place_goals(env):
        p, q = entity_pos(env, obj), entity_pos(env, tgt)
        top = getattr(env.env.objects_dict.get(obj), "top_offset", np.array([0, 0, 0.04]))
        zg = p[2] + max(float(np.asarray(top)[2]) - grasp_below_top, 0.005)
        moves += [(p + [0, 0, above], -1.0), (np.r_[p[:2], zg], 1.0), (np.r_[p[:2], zg + lift], 1.0),
                  (q + [0, 0, lift], 1.0), (q + [0, 0, place], -1.0), (q + [0, 0, lift], -1.0)]
    return moves


def goal_positions(env) -> list[tuple[np.ndarray, np.ndarray]]:
    """(object, target) positions of the task's pick-and-place goals, in goal order."""
    return [(entity_pos(env, o), entity_pos(env, t)) for o, t in pick_place_goals(env)]


def retarget(moves: list[tuple[np.ndarray, float]], demo_goals, goals) -> list[tuple[np.ndarray, float]]:
    """Shift a demonstration's moves to a scene whose objects moved: moves while reaching for the k-th goal's object
    (gripper open, up to the grasp) follow that object, moves while holding it (up to the release) follow its target.
    ``demo_goals`` / ``goals``: ``goal_positions`` in the demonstration's and the current scene (same goal order)."""
    if not goals:
        return list(moves)
    shift = lambda k, i: goals[k][i] - demo_goals[k][i]
    out, k, ref = [], 0, 0                        # ref 0: follow goal k's object, 1: its target
    for p, g in moves:
        if ref == 0 and g > 0:                    # the grasp point: still relative to the object
            d, ref = shift(k, 0), 1
        elif ref == 1 and g < 0:                  # the release point: relative to the target
            d = shift(k, 1)
            if k + 1 < len(goals):
                k, ref = k + 1, 0                 # then on to the next goal's object
            else:
                ref = 2                           # done: the retreat follows the last target
        else:
            d = shift(k, 0) if ref == 0 else shift(k, 1)
        out.append((np.asarray(p) + d, g))
    return out


def _rdp(p: np.ndarray, tol: float) -> list[int]:
    if len(p) <= 2:
        return list(range(len(p)))
    a, b = p[0], p[-1]
    ab = b - a
    L = np.linalg.norm(ab)
    if L < 1e-9:
        d = np.linalg.norm(p - a, axis=1)
    else:
        d = np.linalg.norm(np.cross(p - a, ab / L), axis=1)
    i = int(np.argmax(d))
    if d[i] <= tol:
        return [0, len(p) - 1]
    left, right = _rdp(p[:i + 1], tol), _rdp(p[i:], tol)
    return left + [i + j for j in right[1:]]
