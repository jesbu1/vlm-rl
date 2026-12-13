"""ASPIRE's code-as-policy harness for Metaworld: a primitive API, a sandboxed program runner, rollout traces.

ASPIRE (NVlabs/ASPIRE, Apache-2.0; "Agentic Skills Discovery for Robotics", arXiv:2607.00272) has a coding agent write one
Python program per task against a typed public API (perception, planning, grasping, control), run it in the simulator,
read the recorded traces, repair the program and promote what works into a library of validated skills. Its adapters
cover LIBERO-Pro, Robosuite and BEHAVIOR-1K, behind SAM3 / Contact-GraspNet / IK services. Metaworld needs far less, so
this module vendors only ASPIRE's program contract (the AST rules and builtins of ``cap_harness/runtime.py``) and the
shape of its run artifacts, and puts Metaworld's own observation and our waypoint controller behind a few primitives:

    get_task_context()  -> TaskContext(language)                    the instruction
    get_observation()   -> Observation(hand, object, goal, ...)     Metaworld's observation, plus the goal
    move_to(target, grip=None) -> MoveResult                        the hand to an absolute xyz (cm)
    move_by(delta, grip=None)  -> MoveResult                        a relative move
    open_gripper() / close_gripper() -> MoveResult

Coordinates are centimetres in the camera-aligned frame of ``MetaWorldVecEnv(action_frame="camera")``: +x is right in
the corner camera's image, +y away from the camera along the table, +z up (a rotation of Metaworld's world frame about
z, so positions are absolute). ``object`` is the task's first object (puck, handle, button, ...) from Metaworld's
observation; ``goal`` is the task's goal position, the information ``goal_text`` gives the VLM at the first turn. No
per-task code: every task gets the same primitives.

Programs follow ASPIRE's contract: ``import math`` is the only import; no names or attributes that start with ``_``
(except reading ``__name__``, which is ``"__main__"``, for the ``if __name__ == "__main__":`` idiom); no classes,
``with``, ``global``; set a top-level ``result`` (recorded). The episode ends by itself as soon as Metaworld
reports success, or at its 500-step path limit. Every program runs in a worker subprocess (``ProgramPool``) with a
timeout and a minimal environment; a rejected, crashing or timed-out program is invalid (``outcome["invalid"]``).

Traces (``TraceRecorder``, after ASPIRE's ``docs/run-artifacts.md``): ``outcome.json`` (program_ok, task_success,
termination_reason, error with the program line, simulator steps, the object's distance to the goal at the start and
the end), ``program.py``, ``events.jsonl`` (every API call with the hand and object before and after), ``result.json``
(the program's ``result`` and stdout), ``keyframes/*.png`` (the camera after each motion call) and ``sheet.png`` (all
keyframes on one image).

CLI (``python -m vlmrl.harness.aspire_metaworld``): ``run`` a batch of programs x task variations from a spec file and
write traces + ``summary.json``; ``serve`` the same from an inbox (a local dir or an ``s3://`` prefix) so a remote
simulator host can run a coding agent's batches; ``send`` a batch to such an inbox and wait for its results; ``worker``
is the subprocess side of ``ProgramPool``.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import importlib
import io
import json
import math
import os
import select
import signal
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Sequence

import numpy as np

MAX_PATH_LENGTH = 500            # Metaworld's per-episode simulator-step limit (env.max_path_length)
MAX_PROGRAM_CHARS = 30_000
LIBRARY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "metaworld_skills.py")


# ============================================================================ program-facing values

def _xyz(v) -> tuple[float, float, float]:
    try:
        t = tuple(float(c) for c in v)
    except TypeError:
        raise TypeError(f"expected an (x, y, z) sequence of numbers, got {type(v).__name__}") from None
    if len(t) != 3 or not all(math.isfinite(c) for c in t):
        raise ValueError(f"expected 3 finite numbers (x, y, z), got {v!r}")
    return t


class Vec3(tuple):
    """An immutable (x, y, z) in centimetres: a 3-tuple with elementwise ``+`` / ``-`` (with any 3-sequence), ``*`` and
    ``/`` by a number, ``.x`` / ``.y`` / ``.z``, ``.norm()`` and ``.dist(other)``."""
    __slots__ = ()

    def __new__(cls, xyz=(0.0, 0.0, 0.0)):
        return super().__new__(cls, _xyz(xyz))

    x = property(lambda self: self[0])
    y = property(lambda self: self[1])
    z = property(lambda self: self[2])

    def __add__(self, other):
        return Vec3(a + b for a, b in zip(self, _xyz(other)))

    __radd__ = __add__

    def __sub__(self, other):
        return Vec3(a - b for a, b in zip(self, _xyz(other)))

    def __rsub__(self, other):
        return Vec3(b - a for a, b in zip(self, _xyz(other)))

    def __mul__(self, k):
        return Vec3(a * float(k) for a in self)

    __rmul__ = __mul__

    def __truediv__(self, k):
        return Vec3(a / float(k) for a in self)

    def __neg__(self):
        return Vec3(-a for a in self)

    def norm(self) -> float:
        """Length (cm)."""
        return math.sqrt(sum(a * a for a in self))

    def dist(self, other) -> float:
        """Distance to another point (cm)."""
        return (self - other).norm()

    def __repr__(self):
        return f"Vec3({self[0]:.1f}, {self[1]:.1f}, {self[2]:.1f})"


@dataclass(frozen=True)
class TaskContext:
    language: str          # the task instruction


@dataclass(frozen=True)
class Observation:
    hand: Vec3             # the gripper's position (between the fingers)
    object: Vec3           # the task's object (puck, handle, button, ...), from Metaworld's observation
    goal: Vec3             # the task's goal position (fixed for the episode)
    gripper_opening: float  # 1.0 fully open; smaller when closed (about the object's width when holding one)
    gripper_closed: bool   # the last gripper command was close
    steps_used: int        # simulator steps used so far
    steps_left: int        # simulator steps left before the episode ends (500 in total)


@dataclass(frozen=True)
class MoveResult:
    ok: bool               # the hand reached the target (within tolerance)
    status: str            # "reached" | "blocked" (the hand stopped moving: contact) | "max_legs"
    hand: Vec3             # where the hand ended
    object: Vec3           # where the object is now
    gripper_opening: float
    steps: int             # simulator steps this call used


# ============================================================================ sandbox (after ASPIRE's runtime.py)

class EpisodeEnd(BaseException):
    """Raised inside a program when the episode is over (success or the path limit); never catchable by programs."""


class ProgramTimeout(BaseException):
    """The program ran past its time limit."""


ALLOWED_IMPORTS = frozenset({"math"})
FORBIDDEN_NAMES = frozenset({"BaseException", "KeyboardInterrupt", "SystemExit", "GeneratorExit", "EpisodeEnd",
                             "ProgramTimeout", "eval", "exec", "compile", "open", "getattr", "setattr", "globals",
                             "locals", "vars", "type", "object", "breakpoint", "input", "help", "memoryview"})
# str.format / format_map can traverse attributes from a format string ("{0.__class__}"), past the name checks
FORBIDDEN_ATTRS = frozenset({"format", "format_map", "mro", "gi_frame", "f_globals", "f_locals", "f_back"})


def _restricted_import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
    if level != 0 or name not in ALLOWED_IMPORTS:
        raise ImportError(f"import of {name!r} is not allowed in programs (only math)")
    return importlib.import_module(name)


SAFE_BUILTINS = MappingProxyType({
    "__import__": _restricted_import, "Exception": Exception, "ValueError": ValueError, "TypeError": TypeError,
    "RuntimeError": RuntimeError, "KeyError": KeyError, "IndexError": IndexError, "ZeroDivisionError": ZeroDivisionError,
    "AssertionError": AssertionError, "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "filter": filter, "float": float, "int": int, "isinstance": isinstance, "len": len,
    "list": list, "map": map, "max": max, "min": min, "pow": pow, "print": print, "range": range, "reversed": reversed,
    "round": round, "set": set, "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
    "divmod": divmod, "frozenset": frozenset,
})


class _Validator(ast.NodeVisitor):
    """ASPIRE's program rules (``cap_harness.runtime._ProgramValidator``), plus: no bare ``except`` (it would catch
    the episode's own end), no names of the interpreter's escape hatches, no ``str.format`` attribute traversal."""
    _forbidden_nodes = (ast.AsyncFunctionDef, ast.Await, ast.ClassDef, ast.Delete, ast.Global, ast.ImportFrom,
                        ast.Nonlocal, ast.With, ast.AsyncWith, ast.AsyncFor)

    def generic_visit(self, node):
        if isinstance(node, self._forbidden_nodes):
            raise ValueError(f"line {getattr(node, 'lineno', '?')}: {type(node).__name__} is not allowed in programs")
        super().generic_visit(node)

    def visit_Import(self, node):
        for alias in node.names:
            if alias.name not in ALLOWED_IMPORTS or alias.asname is not None:
                raise ValueError(f"line {node.lineno}: import of {alias.name!r} is not allowed; only `import math`")
        self.generic_visit(node)

    def visit_Attribute(self, node):
        if node.attr.startswith("_") or node.attr in FORBIDDEN_ATTRS:
            raise ValueError(f"line {node.lineno}: attribute {node.attr!r} is not allowed")
        self.generic_visit(node)

    def visit_Name(self, node):
        # reading the plain name `__name__` is harmless and models write `if __name__ == "__main__": main()` by habit
        # (Qwen3.5-9B: in nearly every program, which the underscore rule then rejected as a whole)
        if node.id == "__name__" and isinstance(node.ctx, ast.Load):
            return
        if node.id.startswith("_") or node.id in FORBIDDEN_NAMES:
            raise ValueError(f"line {node.lineno}: name {node.id!r} is not allowed")
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        if node.name.startswith("_"):
            raise ValueError(f"line {node.lineno}: function names may not start with '_'")
        for a in node.args.args + node.args.kwonlyargs + node.args.posonlyargs:
            if a.arg.startswith("_"):
                raise ValueError(f"line {node.lineno}: argument names may not start with '_'")
        self.generic_visit(node)

    def visit_ExceptHandler(self, node):
        if node.type is None:
            raise ValueError(f"line {node.lineno}: bare `except:` is not allowed; catch Exception")
        self.generic_visit(node)


def validate(code: str, filename: str = "<program>"):
    """Parse and check a program against the rules; returns the compiled code object or raises ValueError."""
    if not isinstance(code, str) or not code.strip():
        raise ValueError("empty program")
    if len(code) > MAX_PROGRAM_CHARS:
        raise ValueError(f"program longer than {MAX_PROGRAM_CHARS} characters")
    try:
        tree = ast.parse(code, filename=filename, mode="exec")
    except SyntaxError as e:
        raise ValueError(f"line {e.lineno}: syntax error: {e.msg}") from None
    _Validator().visit(tree)
    try:
        return compile(tree, filename, "exec")
    except SyntaxError as e:          # found only when compiling, e.g. `return` outside a function
        raise ValueError(f"line {e.lineno}: syntax error: {e.msg}") from None


def _jsonable(v, depth: int = 0):
    if depth > 6:
        return repr(v)[:200]
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else repr(v)
    if isinstance(v, (list, tuple)):
        return [_jsonable(x, depth + 1) for x in list(v)[:200]]
    if isinstance(v, dict):
        return {str(k): _jsonable(x, depth + 1) for k, x in list(v.items())[:200]}
    if isinstance(v, (TaskContext, Observation, MoveResult)):
        return {k: _jsonable(getattr(v, k), depth + 1) for k in v.__dataclass_fields__}
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return repr(v)[:500]


# ============================================================================ the episode behind the primitives

def _r(v) -> list[float]:
    return [round(float(c), 2) for c in v]


class Episode:
    """One Metaworld episode on slot 0 of a ``MetaWorldVecEnv(action_frame="camera")`` (or anything with its ``reset`` /
    ``step`` / ``to_frame``), driven through the primitive API. ``max_legs``: controller turns per ``move_to`` (each
    moves the hand at most ``max_delta`` = 10 cm); ``tol``: cm for ``MoveResult.ok``."""

    def __init__(self, vec, start_state: dict, instruction: str | None = None, recorder=None, max_legs: int = 25,
                 tol: float = 1.0):
        self.vec, self.start_state, self.recorder = vec, start_state, recorder
        self.max_legs, self.tol = max_legs, tol
        instruction = instruction or start_state.get("instruction")
        if instruction is None:
            from vlmrl.envs.metaworld import task_text
            try:
                instruction = task_text(start_state["env_name"])
            except KeyError:               # not a Metaworld task (test stand-ins)
                instruction = str(start_state["env_name"])
        self.instruction = instruction
        self.obs = vec.reset([start_state])[0]
        self.closed = False
        self.success = False
        self.truncated = False
        self.calls = self.legs = 0
        self.end_reason: str | None = None
        self.obj_dist_start = float(self.obs.extras.get("mw_obj_dist", float("nan")))
        if recorder is not None:
            recorder.frame(self.obs.image, "start")

    # ---------------------------------------------------------------- state
    def positions(self, obs=None):
        obs = obs if obs is not None else self.obs
        hand = Vec3(self.vec.to_frame(0, np.asarray(obs.state[:3], dtype=float)))
        ex = obs.extras or {}
        obj = hand + ex["object_offset"] if ex.get("object_offset") is not None else hand
        goal = hand + ex["goal_offset"] if ex.get("goal_offset") is not None else hand
        return hand, obj, goal

    @property
    def steps_used(self) -> int:
        return int((self.obs.extras or {}).get("path", 0))

    def _record(self, ev: dict, frame: bool = False):
        if self.recorder is not None:
            self.recorder.event(ev)
            if frame:
                self.recorder.frame(self.obs.image, f"{ev['i']:03d}_{ev['tool']}")

    def _leg(self, delta, grip_cmd: float):
        r = self.vec.step([0], [np.r_[np.asarray(delta, dtype=float), grip_cmd]])[0]
        self.obs = r.obs
        self.legs += 1
        if r.info.get("success"):
            self.success, self.end_reason = True, "task_succeeded"
        elif r.truncated:
            self.truncated, self.end_reason = True, "environment_truncated"
        return r

    @staticmethod
    def _grip_cmd(grip) -> float:
        if grip is None:
            return 0.0
        if isinstance(grip, str) and grip.lower() in ("close", "closed"):
            return -1.0
        if isinstance(grip, str) and grip.lower() == "open":
            return 1.0
        raise ValueError(f'grip must be None, "open" or "close", got {grip!r}')

    # ---------------------------------------------------------------- primitives
    def get_task_context(self) -> TaskContext:
        """The task: ``.language`` is the instruction."""
        self.calls += 1
        return TaskContext(language=self.instruction)

    def get_observation(self) -> Observation:
        """Where the hand, the task's object and the goal are now (cm, camera-aligned), and the gripper."""
        self.calls += 1
        hand, obj, goal = self.positions()
        used = self.steps_used
        o = Observation(hand=hand, object=obj, goal=goal, gripper_opening=round(float(self.obs.state[3]), 3),
                        gripper_closed=self.closed, steps_used=used,
                        steps_left=max(0, int((self.obs.extras or {}).get("max_path", MAX_PATH_LENGTH)) - used))
        self._record({"i": self.calls, "tool": "get_observation", "t": used, "hand": _r(hand), "object": _r(obj),
                      "goal": _r(goal), "gripper_opening": o.gripper_opening})
        return o

    def move_to(self, target, grip=None) -> MoveResult:
        """Move the hand to ``target`` (x, y, z cm) in straight legs of at most 10 cm, holding the gripper (``grip``:
        None keeps it, "open" / "close" changes it first). Stops early when the hand is blocked."""
        return self._move(Vec3(target), self._grip_cmd(grip), "move_to", {"target": _r(Vec3(target)), "grip": grip})

    def move_by(self, delta, grip=None) -> MoveResult:
        """Move the hand by ``delta`` (dx, dy, dz cm) from where it is."""
        hand, _, _ = self.positions()
        d = Vec3(delta)
        return self._move(hand + d, self._grip_cmd(grip), "move_by", {"delta": _r(d), "grip": grip})

    def open_gripper(self) -> MoveResult:
        """Open the gripper (the hand stays put)."""
        hand, _, _ = self.positions()
        return self._move(hand, 1.0, "open_gripper", {})

    def close_gripper(self) -> MoveResult:
        """Close the gripper (it keeps squeezing until opened); the hand stays put."""
        hand, _, _ = self.positions()
        return self._move(hand, -1.0, "close_gripper", {})

    def _move(self, target: Vec3, grip_cmd: float, tool: str, args: dict) -> MoveResult:
        if self.end_reason:              # a program's `finally:` cannot keep moving after the episode ended
            raise EpisodeEnd(self.end_reason)
        self.calls += 1
        hand0, obj0, _ = self.positions()
        t0 = self.steps_used
        status, legs = "max_legs", 0
        if grip_cmd:
            self.closed = grip_cmd < 0
        try:
            for leg in range(self.max_legs):
                hand, _, _ = self.positions()
                d = target - hand
                # the first leg always runs (a 1 cm move is a move), unless there is nothing to do at all
                if (d.norm() <= self.tol and leg > 0) or (leg == 0 and d.norm() < 0.05 and not grip_cmd):
                    status = "reached"
                    break
                r = self._leg(d, grip_cmd if leg == 0 else 0.0)
                legs += 1
                if self.end_reason:
                    status = "episode_end"
                    break
                if r.info.get("stop") == "blocked":
                    hand, _, _ = self.positions()
                    status = "reached" if (target - hand).norm() <= self.tol else "blocked"
                    break
            else:
                hand, _, _ = self.positions()
                if (target - hand).norm() <= self.tol:
                    status = "reached"
        finally:
            hand, obj, _ = self.positions()
            ev = {"i": self.calls, "tool": tool, **args, "status": status, "legs": legs, "t": [t0, self.steps_used],
                  "hand": [_r(hand0), _r(hand)], "object": [_r(obj0), _r(obj)],
                  "gripper_opening": round(float(self.obs.state[3]), 3), "closed": self.closed}
            self._record(ev, frame=True)
        if self.end_reason:
            raise EpisodeEnd(self.end_reason)
        return MoveResult(ok=status == "reached", status=status, hand=hand, object=obj,
                          gripper_opening=round(float(self.obs.state[3]), 3), steps=self.steps_used - t0)

    def tools(self) -> dict:
        return {"get_task_context": self.get_task_context, "get_observation": self.get_observation,
                "move_to": self.move_to, "move_by": self.move_by, "open_gripper": self.open_gripper,
                "close_gripper": self.close_gripper, "Vec3": Vec3}


# ============================================================================ running one program

def load_library(spec: str | None) -> str:
    """Skill-library source: "metaworld" (``vlmrl/harness/metaworld_skills.py``), a file path, or ""/None/"none"."""
    if not spec or spec == "none":
        return ""
    path = LIBRARY_PATH if spec in ("metaworld", "default") else spec
    with open(path) as f:
        return f.read()


def _where(exc: BaseException, sources: dict[str, str]) -> str:
    """The innermost program / library line in a traceback."""
    for fr in reversed(traceback.extract_tb(exc.__traceback__)):
        if fr.filename in sources:
            lines = sources[fr.filename].splitlines()
            src = lines[fr.lineno - 1].strip() if fr.lineno and fr.lineno <= len(lines) else ""
            return f"{fr.filename} line {fr.lineno} in {fr.name}: {src}"
    return ""


@contextlib.contextmanager
def _alarm(seconds: float):
    """SIGALRM -> ProgramTimeout in the main thread (worker processes); a no-op elsewhere (the pool kills the worker)."""
    if seconds <= 0 or threading.current_thread() is not threading.main_thread() or not hasattr(signal, "setitimer"):
        yield
        return

    def fire(signum, frame):
        raise ProgramTimeout(f"program ran longer than {seconds:g} s")
    old = signal.signal(signal.SIGALRM, fire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def run_program(code: str, vec, start_state: dict, library: str = "", timeout_s: float = 30.0, recorder=None,
                instruction: str | None = None, max_stdout: int = 4000) -> dict:
    """Run one program as one closed-loop episode. Returns the outcome (``invalid``: rejected, crashed, timed out)."""
    t0 = time.time()
    out = {"program_ok": False, "task_success": False, "termination_reason": "", "error": None, "invalid": True}
    try:
        lib_code = validate(library, "<library>") if library.strip() else None
        prog = validate(code, "<program>")
    except ValueError as e:
        out.update(termination_reason="program_rejected", error=f"program rejected: {e}")
        if recorder is not None:
            recorder.program(code, library)
            recorder.finish(out)
        return _finish(out, None, t0)
    if recorder is not None:
        recorder.program(code, library)
    ep = Episode(vec, start_state, instruction=instruction, recorder=recorder)
    ns: dict[str, Any] = {"__builtins__": SAFE_BUILTINS, "__name__": "__main__", **ep.tools()}
    buf = io.StringIO()
    sources = {"<program>": code, "<library>": library}
    try:
        with _alarm(timeout_s), contextlib.redirect_stdout(buf):
            if lib_code is not None:
                exec(lib_code, ns, ns)      # noqa: S102 - AST-validated, in a worker subprocess with a timeout
            exec(prog, ns, ns)              # noqa: S102
        out.update(program_ok=True, invalid=False, termination_reason="program_completed")
    except EpisodeEnd as e:
        out.update(program_ok=True, invalid=False, termination_reason=str(e))
    except ProgramTimeout as e:
        out.update(termination_reason="timeout", error=f"{e} ({_where(e, sources)})")
    except Exception as e:  # noqa: BLE001 - the program's own error
        out.update(termination_reason="program_error",
                   error=f"{type(e).__name__}: {str(e)[:300]} ({_where(e, sources)})")
    out["result"] = _jsonable(ns.get("result"))
    s = buf.getvalue()
    out["stdout"] = s if len(s) <= max_stdout else s[:max_stdout] + f"... [{len(s) - max_stdout} more chars]"
    return _finish(out, ep, t0)


def _finish(out: dict, ep: Episode | None, t0: float) -> dict:
    out["wall_s"] = round(time.time() - t0, 3)
    if ep is not None:
        ex = ep.obs.extras or {}
        hand, obj, goal = ep.positions()
        out.update(task_success=ep.success, sim_steps=ep.steps_used, calls=ep.calls, legs=ep.legs,
                   mw_obj_dist=float(ex.get("mw_obj_dist", float("nan"))), mw_progress=float(ex.get("mw_progress", 0.0)),
                   obj_dist_start=ep.obj_dist_start, final={"hand": _r(hand), "object": _r(obj), "goal": _r(goal)},
                   object_offset=ex.get("object_offset"), goal_offset=ex.get("goal_offset"))
        if ep.success:                    # success ends the program; it counts whatever the program would have done
            out["task_success"] = True
    if ep is not None and ep.recorder is not None:
        ep.recorder.finish(out)
    return out


# ============================================================================ traces

class TraceRecorder:
    """ASPIRE-style run artifacts for one episode under ``root``: program.py, events.jsonl, outcome.json, result.json,
    keyframes/*.png (the camera after each motion call; ``frames=False`` skips images), sheet.png (all keyframes)."""

    def __init__(self, root: str, frames: bool = True, max_events: int = 500, max_frames: int = 40):
        self.root, self.frames, self.max_events, self.max_frames = root, frames, max_events, max_frames
        os.makedirs(root, exist_ok=True)
        self.events: list[dict] = []
        self.keyframes: list[tuple[str, np.ndarray]] = []

    def program(self, code: str, library: str = ""):
        with open(os.path.join(self.root, "program.py"), "w") as f:
            f.write(code if isinstance(code, str) else repr(code))
        self.library_sha = hashlib.sha256((library or "").encode()).hexdigest()[:12]

    def event(self, ev: dict):
        if len(self.events) < self.max_events:
            self.events.append(ev)

    def frame(self, image, name: str):
        if self.frames and image is not None and len(self.keyframes) < self.max_frames:
            self.keyframes.append((name, np.asarray(image, dtype=np.uint8)))

    def finish(self, outcome: dict):
        res = {"result": outcome.pop("result", None), "stdout": outcome.pop("stdout", "")}
        outcome["library_sha"] = getattr(self, "library_sha", "")
        with open(os.path.join(self.root, "outcome.json"), "w") as f:
            json.dump(outcome, f, indent=1)
        with open(os.path.join(self.root, "result.json"), "w") as f:
            json.dump(res, f, indent=1)
        with open(os.path.join(self.root, "events.jsonl"), "w") as f:
            for ev in self.events:
                f.write(json.dumps(ev) + "\n")
        outcome.update(res)
        if not self.keyframes:
            return
        from PIL import Image, ImageDraw
        kd = os.path.join(self.root, "keyframes")
        os.makedirs(kd, exist_ok=True)
        for name, img in self.keyframes:
            Image.fromarray(img).save(os.path.join(kd, f"{name}.png"))
        tile, cols = 160, 5
        rows = -(-len(self.keyframes) // cols)
        sheet = Image.new("RGB", (cols * tile, rows * tile), "white")
        draw = ImageDraw.Draw(sheet)
        for j, (name, img) in enumerate(self.keyframes):
            x, y = (j % cols) * tile, (j // cols) * tile
            sheet.paste(Image.fromarray(img).resize((tile, tile)), (x, y))
            draw.rectangle([x, y, x + 8 + 6 * len(name), y + 12], fill="black")
            draw.text((x + 3, y + 1), name, fill="white")
        sheet.save(os.path.join(self.root, "sheet.png"))


# ============================================================================ worker subprocesses

def _resolve(path: str):
    mod, fn = path.split(":")
    return getattr(importlib.import_module(mod), fn)


def make_vec(benchmark: str, frames: bool, env_kwargs: dict | None = None, vec_factory: str | None = None):
    """The simulator for a worker: ``MetaWorldVecEnv(benchmark, action_frame="camera")``, rendering only for traces."""
    kw = dict(env_kwargs or {})
    if vec_factory:
        return _resolve(vec_factory)(benchmark=benchmark, render=frames, **kw)
    from vlmrl.envs.metaworld import MetaWorldVecEnv
    return MetaWorldVecEnv(benchmark, action_frame="camera", render=frames, **kw)


def run_job(job: dict, cache: dict, env_kwargs: dict | None = None, vec_factory: str | None = None) -> dict:
    """One job: {"id", "code", "start_state", "library" (source), "timeout_s", "trace_dir" (optional), "frames"}."""
    st = job["start_state"]
    frames = bool(job.get("frames")) and bool(job.get("trace_dir"))
    key = (st.get("benchmark"), frames)
    if key not in cache:
        cache[key] = make_vec(st.get("benchmark"), frames, env_kwargs, vec_factory)
    rec = TraceRecorder(job["trace_dir"], frames=frames) if job.get("trace_dir") else None
    out = run_program(job.get("code", ""), cache[key], st, library=job.get("library", "") or "",
                      timeout_s=float(job.get("timeout_s", 30.0)), recorder=rec, instruction=job.get("instruction"))
    out["id"] = job.get("id")
    return out


def harness_error(job: dict, message: str) -> dict:
    return {"id": job.get("id"), "program_ok": False, "task_success": False, "invalid": True,
            "termination_reason": "harness_error", "error": message[-2000:]}


def worker_main(argv=None) -> None:
    """``python -m vlmrl.harness.aspire_metaworld worker``: JSON lines in on stdin, one outcome line out per job. The
    protocol runs on a private copy of stdout; fd 1 goes to stderr, so prints from C libraries cannot corrupt it."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--env_kwargs", default="{}")
    ap.add_argument("--vec_factory", default="")
    ap.add_argument("--warm", default="", help="benchmark to build before reporting ready (e.g. ML10)")
    a = ap.parse_args(argv)
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    env_kwargs = json.loads(a.env_kwargs)
    cache: dict = {}
    if a.warm and not a.vec_factory:
        from vlmrl.envs.metaworld import benchmark
        benchmark(a.warm, 0)
    proto.write(json.dumps({"ready": True}) + "\n")
    for line in sys.stdin:
        if not line.strip():
            continue
        job = json.loads(line)
        try:
            out = run_job(job, cache, env_kwargs, a.vec_factory or None)
        except Exception as e:  # noqa: BLE001 - a harness failure, reported per job
            out = harness_error(job, f"{type(e).__name__}: {e}\n{traceback.format_exc()}")
        proto.write(json.dumps(out) + "\n")


_ENV_KEEP = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "PYTHONPATH", "VIRTUAL_ENV", "LD_LIBRARY_PATH", "MUJOCO_GL",
             "PYOPENGL_PLATFORM", "EGL_PLATFORM", "MUJOCO_EGL_DEVICE_ID", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES",
             "NVIDIA_DRIVER_CAPABILITIES", "XDG_RUNTIME_DIR", "DISPLAY")


class _Worker:
    def __init__(self, pool: "ProgramPool", idx: int):
        self.pool, self.idx, self.proc, self.buf = pool, idx, None, b""

    def start(self):
        p = self.pool
        env = {k: os.environ[k] for k in _ENV_KEEP if k in os.environ}
        env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
        if "PYTHONPATH" not in env:     # the worker must import this package from wherever the parent did
            env["PYTHONPATH"] = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        cmd = [p.python, "-m", "vlmrl.harness.aspire_metaworld", "worker", "--env_kwargs", json.dumps(p.env_kwargs)]
        if p.vec_factory:
            cmd += ["--vec_factory", p.vec_factory]
        if p.warm:
            cmd += ["--warm", p.warm]
        self.log = open(os.path.join(p.log_dir, f"worker{self.idx}.log"), "ab") if p.log_dir else subprocess.DEVNULL
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, env=env,
                                     start_new_session=True)
        self.buf = b""
        line = self._readline(time.time() + p.startup_timeout_s)
        if line is None or not json.loads(line).get("ready"):
            self.kill()
            raise RuntimeError(f"program worker {self.idx} did not start (see {p.log_dir or 'stderr'})")

    def _readline(self, deadline: float) -> bytes | None:
        fd = self.proc.stdout.fileno()
        while b"\n" not in self.buf:
            left = deadline - time.time()
            if left <= 0:
                return None
            r, _, _ = select.select([fd], [], [], min(left, 1.0))
            if r:
                chunk = os.read(fd, 1 << 16)
                if not chunk:
                    return None             # the worker died
                self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return line

    def run(self, job: dict) -> dict:
        if self.proc is None or self.proc.poll() is not None:
            self.start()
        limit = float(job.get("timeout_s", self.pool.timeout_s))
        job = {**job, "timeout_s": limit}
        try:
            self.proc.stdin.write((json.dumps(job) + "\n").encode())
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            self.kill()
            return harness_error(job, "worker pipe closed")
        line = self._readline(time.time() + limit + self.pool.grace_s)
        if line is None:
            died = self.proc.poll() is not None
            self.kill()
            if died:     # e.g. the program exhausted memory: its fault, like an exception
                return {**harness_error(job, "the worker died running this program"), "termination_reason": "crashed"}
            return {"id": job.get("id"), "program_ok": False, "task_success": False, "invalid": True,
                    "termination_reason": "timeout", "error": f"no result within {limit + self.pool.grace_s:g} s"}
        return json.loads(line)

    def kill(self):
        if self.proc is not None:
            with contextlib.suppress(Exception):
                os.killpg(self.proc.pid, signal.SIGKILL)
            with contextlib.suppress(Exception):
                self.proc.wait(timeout=10)
        self.proc, self.buf = None, b""


class ProgramPool:
    """Persistent worker subprocesses that run programs one at a time, each with a timeout: the program's own alarm
    (``timeout_s``), then a kill after ``grace_s`` more. Workers get a minimal environment (no credentials). ``warm``
    builds that benchmark in each worker before it reports ready. ``vec_factory`` ("module:callable") replaces
    Metaworld (tests use ``vlmrl.harness.fakes:PointMassVecEnv``)."""

    def __init__(self, workers: int = 8, timeout_s: float = 30.0, grace_s: float = 30.0, env_kwargs: dict | None = None,
                 vec_factory: str | None = None, warm: str = "", log_dir: str | None = None,
                 startup_timeout_s: float = 900.0, python: str = sys.executable):
        self.n, self.timeout_s, self.grace_s = int(workers), float(timeout_s), float(grace_s)
        self.env_kwargs, self.vec_factory, self.warm = dict(env_kwargs or {}), vec_factory, warm
        self.log_dir, self.startup_timeout_s, self.python = log_dir, float(startup_timeout_s), python
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        self.workers = [_Worker(self, i) for i in range(self.n)]
        self._lock = threading.Lock()

    def run(self, jobs: Sequence[dict]) -> list[dict]:
        """Outcomes in job order; jobs run in parallel over the workers."""
        from concurrent.futures import ThreadPoolExecutor
        jobs = list(jobs)
        out: list[dict | None] = [None] * len(jobs)
        nxt = iter(range(len(jobs)))

        def drain(w: _Worker):
            while True:
                with self._lock:
                    i = next(nxt, None)
                if i is None:
                    return
                try:
                    out[i] = w.run(jobs[i])
                except Exception as e:  # noqa: BLE001 - e.g. a worker that cannot start
                    w.kill()
                    out[i] = harness_error(jobs[i], f"{type(e).__name__}: {e}")
        with ThreadPoolExecutor(self.n) as ex:
            list(ex.map(drain, self.workers[:max(1, min(self.n, len(jobs)))]))
        return out  # type: ignore[return-value]

    def close(self):
        for w in self.workers:
            if w.proc is not None:
                with contextlib.suppress(Exception):
                    w.proc.stdin.close()
            w.kill()


# ============================================================================ prompt documentation

API_DOC = '''\
Coordinates are centimeters, seen from the fixed camera: +x is right in the camera image, +y is away from the camera
(toward the back of the table), +z is up. Positions are absolute points in that frame.

Values:
- Vec3: an immutable (x, y, z) tuple with .x .y .z, elementwise + and - with any 3-sequence, * and / by a number,
  .norm() (length) and .dist(other). Example: `above = obs.object + (0, 0, 10)`; `Vec3((1, 2, 3))`.

Functions (call them directly; no import needed):
- get_task_context() -> TaskContext with .language: the task instruction.
- get_observation() -> Observation with
    .hand: Vec3, the gripper's position (between the fingers)
    .object: Vec3, the task's object (the puck, ball, peg, handle, button, door or window handle, ... the task acts on)
    .goal: Vec3, the task's goal position (fixed for the episode; for some tasks it is where the object must go, for
           others where the hand or the handle must end up)
    .gripper_opening: float, 1.0 fully open, smaller when closed (about the object's width when holding one)
    .gripper_closed: bool, the last gripper command was close
    .steps_used, .steps_left: simulator steps used / left (the episode has 500; the hand moves at most 1 cm per step)
- move_to(target, grip=None) -> MoveResult: move the hand to target (a Vec3 or (x, y, z)) in straight lines, at most
  10 cm per controller turn, slowing down near the target. grip=None keeps the gripper as it is; "open" or "close"
  changes it at the start of the move. Stops early if the hand is blocked (contact).
- move_by(delta, grip=None) -> MoveResult: the same, relative to the hand: move_by((0, 0, -5)) lowers it 5 cm.
- open_gripper() -> MoveResult / close_gripper() -> MoveResult: change the gripper, the hand stays put; a closed
  gripper keeps squeezing (holding what is between its fingers) until it is opened.
- MoveResult has .ok (the target was reached within 1 cm), .status ("reached", "blocked" or "max_legs"), .hand and
  .object (Vec3, after the move), .gripper_opening and .steps (simulator steps the call used).

The episode ends by itself as soon as the task is done (the program stops there), or when the 500 steps are used.
'''

RULES_DOC = '''\
Program rules: plain Python 3. `import math` is the only import allowed (no numpy, no other modules, no files). Names
and attributes may not start with an underscore; no classes, `with`, `global`, `nonlocal`, bare `except:`, eval, exec,
open, getattr or str.format (use f-strings). print() output is recorded. Set a variable `result` at the end (anything,
e.g. a dict of what you measured).'''


def library_doc(source: str, mode: str = "signatures") -> str:
    """The skill library for a prompt: each public function's signature and docstring (``mode="signatures"``), or the
    whole source (``"source"``)."""
    if not source.strip():
        return ""
    if mode == "source":
        return source.strip()
    tree = ast.parse(source)
    parts = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            sig = f"{node.name}({ast.unparse(node.args)})"
            if node.returns is not None:
                sig += f" -> {ast.unparse(node.returns)}"
            doc = ast.get_docstring(node) or ""
            parts.append(f"- {sig}\n" + "\n".join("    " + ln for ln in doc.splitlines()))
    return "\n".join(parts)


# ============================================================================ batches (the coding agent's loop)

def _parse_tasks(spec) -> list[int]:
    if isinstance(spec, int):
        return [spec]
    if isinstance(spec, str):
        out = []
        for part in spec.split(","):
            if "-" in part:
                a, b = part.split("-")
                out += list(range(int(a), int(b) + 1))
            elif part.strip():
                out.append(int(part))
        return out
    return [int(x) for x in spec]


def spec_jobs(spec: dict, base_dir: str, out_dir: str) -> list[dict]:
    """A batch spec -> jobs. Spec: {"benchmark": "ML10", "library": "metaworld" | "none" | <path>, "timeout_s": 60,
    "runs": [{"name", "program": <path> | "code": <str>, "env_name": "push-v3", "split": "train" | "test",
    "tasks": "0-9" (variation indices), "frames": <first n variations with keyframes, default 3>,
    "library": <overrides the batch's>}]}. Traces go to <out_dir>/<name>/v<variation>/."""
    jobs = []
    for run in spec["runs"]:
        code = run.get("code")
        if code is None:
            with open(os.path.join(base_dir, run["program"])) as f:
                code = f.read()
        lib_spec = run.get("library", spec.get("library", "none"))
        if lib_spec not in (None, "", "none", "metaworld", "default") and not os.path.isabs(lib_spec):
            lib_spec = os.path.join(base_dir, lib_spec)
        library = load_library(lib_spec)
        frames_n = int(run.get("frames", spec.get("frames", 3)))
        bench = run.get("benchmark", spec.get("benchmark", "ML10"))
        for j, t in enumerate(_parse_tasks(run.get("tasks", "0-9"))):
            st = {"benchmark": bench, "split": run.get("split", "train"), "env_name": run["env_name"], "task": t,
                  "seed": 1000 + t}
            jobs.append({"id": f"{run['name']}/v{t:02d}", "name": run["name"], "code": code, "library": library,
                         "start_state": st, "timeout_s": float(run.get("timeout_s", spec.get("timeout_s", 60.0))),
                         "trace_dir": os.path.join(out_dir, run["name"], f"v{t:02d}"), "frames": j < frames_n})
    return jobs


def summarize(jobs: list[dict], outs: list[dict]) -> dict:
    by: dict[str, list[dict]] = {}
    for j, o in zip(jobs, outs):
        by.setdefault(j["name"], []).append(o)
    summ = {}
    for name, os_ in by.items():
        term: dict[str, int] = {}
        for o in os_:
            term[o.get("termination_reason", "?")] = term.get(o.get("termination_reason", "?"), 0) + 1
        fin = [o["mw_obj_dist"] * 100 for o in os_ if isinstance(o.get("mw_obj_dist"), float) and math.isfinite(o["mw_obj_dist"])]
        st = [o["obj_dist_start"] * 100 for o in os_ if isinstance(o.get("obj_dist_start"), float) and math.isfinite(o["obj_dist_start"])]
        summ[name] = {"n": len(os_), "success": sum(bool(o.get("task_success")) for o in os_),
                      "rate": float(np.mean([bool(o.get("task_success")) for o in os_])),
                      "invalid": sum(bool(o.get("invalid")) for o in os_), "terminations": term,
                      "obj_dist_cm_start": round(float(np.mean(st)), 1) if st else None,
                      "obj_dist_cm_end": round(float(np.mean(fin)), 1) if fin else None,
                      "sim_steps": round(float(np.mean([o.get("sim_steps", 0) for o in os_])), 1),
                      "failed": [o.get("id") for o in os_ if not o.get("task_success")],
                      "errors": sorted({o.get("error") for o in os_ if o.get("error")})[:5]}
    return summ


def run_batch(spec_path: str, out_dir: str, pool: ProgramPool) -> dict:
    with open(spec_path) as f:
        spec = json.load(f)
    os.makedirs(out_dir, exist_ok=True)
    jobs = spec_jobs(spec, os.path.dirname(os.path.abspath(spec_path)), out_dir)
    t0 = time.time()
    outs = pool.run(jobs)
    with open(os.path.join(out_dir, "results.jsonl"), "w") as f:
        for j, o in zip(jobs, outs):
            row = {k: v for k, v in o.items() if k not in ("stdout", "result")}
            f.write(json.dumps({"name": j["name"], **j["start_state"], **row}) + "\n")
    summ = {"wall_s": round(time.time() - t0, 1), "episodes": len(jobs), "runs": summarize(jobs, outs)}
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summ, f, indent=1)
    return summ


def print_summary(summ: dict) -> None:
    print(f"{summ['episodes']} episodes in {summ['wall_s']} s")
    for name, s in summ["runs"].items():
        print(f"  {name:40s} {s['success']:3d}/{s['n']:<3d} invalid {s['invalid']:<3d} obj->goal {s['obj_dist_cm_start']} "
              f"-> {s['obj_dist_cm_end']} cm  steps {s['sim_steps']}  {s['terminations']}")
        for e in s["errors"]:
            print(f"      error: {e}")


# ---------------------------------------------------------------- inbox / outbox (local dirs or s3:// prefixes)

def _is_s3(uri: str) -> bool:
    return uri.startswith("s3://")


def _ls(uri: str) -> list[str]:
    if _is_s3(uri):
        r = subprocess.run(["aws", "s3", "ls", uri.rstrip("/") + "/"], capture_output=True, text=True)
        return [ln.split()[-1] for ln in r.stdout.splitlines() if ln.strip() and not ln.strip().startswith("PRE")]
    return sorted(os.listdir(uri)) if os.path.isdir(uri) else []


def _cp(src: str, dst: str) -> None:
    if _is_s3(src) or _is_s3(dst):
        subprocess.run(["aws", "s3", "cp", "--only-show-errors", src, dst], check=True)
    else:
        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        import shutil
        shutil.copyfile(src, dst)


def _join(uri: str, name: str) -> str:
    return uri.rstrip("/") + "/" + name


def _extract(tf, dest: str) -> None:
    try:
        tf.extractall(dest, filter="data")      # no absolute paths / links out of dest
    except TypeError:                           # Python without extraction filters
        tf.extractall(dest)                     # noqa: S202


def serve(inbox: str, outbox: str, work: str, pool: ProgramPool, hours: float, poll_s: float = 10.0) -> None:
    """Run every ``<batch>.tgz`` that appears in ``inbox`` (a spec.json plus its programs), writing ``<batch>.out.tgz``
    (traces + summary.json) and ``<batch>.summary.json`` to ``outbox``; a heartbeat file says the server is alive."""
    import tarfile
    done = {n[:-len(".out.tgz")] for n in _ls(outbox) if n.endswith(".out.tgz")}
    t_end = time.time() + hours * 3600
    os.makedirs(work, exist_ok=True)
    last_beat = 0.0
    while time.time() < t_end:
        if time.time() - last_beat > 60:
            hb = os.path.join(work, "heartbeat.json")
            with open(hb, "w") as f:
                json.dump({"time": time.time(), "done": sorted(done)[-20:]}, f)
            _cp(hb, _join(outbox, "heartbeat.json"))
            last_beat = time.time()
        todo = [n[:-4] for n in _ls(inbox) if n.endswith(".tgz") and n[:-4] not in done]
        if not todo:
            time.sleep(poll_s)
            continue
        name = sorted(todo)[0]
        bdir = os.path.join(work, name)
        os.makedirs(bdir, exist_ok=True)
        _cp(_join(inbox, name + ".tgz"), os.path.join(work, name + ".tgz"))
        with tarfile.open(os.path.join(work, name + ".tgz")) as tf:
            _extract(tf, os.path.join(bdir, "in"))
        try:
            summ = run_batch(os.path.join(bdir, "in", "spec.json"), os.path.join(bdir, "out"), pool)
        except Exception as e:  # noqa: BLE001 - a bad spec: report it, keep serving
            summ = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
            os.makedirs(os.path.join(bdir, "out"), exist_ok=True)
            with open(os.path.join(bdir, "out", "summary.json"), "w") as f:
                json.dump(summ, f, indent=1)
        print(json.dumps({"batch": name, **{k: v for k, v in summ.items() if k != "runs"}}), flush=True)
        with tarfile.open(os.path.join(work, name + ".out.tgz"), "w:gz") as tf:
            tf.add(os.path.join(bdir, "out"), arcname=name)
        _cp(os.path.join(bdir, "out", "summary.json"), _join(outbox, name + ".summary.json"))
        _cp(os.path.join(work, name + ".out.tgz"), _join(outbox, name + ".out.tgz"))
        done.add(name)


def send(batch_dir: str, inbox: str, outbox: str, dest: str, name: str | None = None, wait_s: float = 7200.0,
         poll_s: float = 15.0) -> dict:
    """Pack ``batch_dir`` (spec.json + programs), put it in ``inbox``, wait for ``outbox`` to have the result, unpack it
    under ``dest`` and return its summary."""
    import tarfile
    import tempfile
    name = name or f"{time.strftime('%Y%m%d-%H%M%S')}-{os.path.basename(os.path.abspath(batch_dir))}"
    with tempfile.TemporaryDirectory() as tmp:
        tgz = os.path.join(tmp, name + ".tgz")
        with tarfile.open(tgz, "w:gz") as tf:
            for f in sorted(os.listdir(batch_dir)):
                tf.add(os.path.join(batch_dir, f), arcname=f)
        _cp(tgz, _join(inbox, name + ".tgz"))
        t0 = time.time()
        while time.time() - t0 < wait_s:
            if name + ".out.tgz" in _ls(outbox):
                break
            time.sleep(poll_s)
        else:
            raise TimeoutError(f"no result for {name} in {outbox} after {wait_s:g} s")
        _cp(_join(outbox, name + ".out.tgz"), os.path.join(tmp, "out.tgz"))
        os.makedirs(dest, exist_ok=True)
        with tarfile.open(os.path.join(tmp, "out.tgz")) as tf:
            _extract(tf, dest)
    with open(os.path.join(dest, name, "summary.json")) as f:
        summ = json.load(f)
    summ["batch"], summ["latency_s"] = name, round(time.time() - t0, 1)
    return summ


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "worker":
        return worker_main(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("run", "serve"):
        p = sub.add_parser(cmd)
        p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
        p.add_argument("--warm", default="ML10")
        p.add_argument("--env_kwargs", default="{}", help="JSON, extra MetaWorldVecEnv kwargs")
        p.add_argument("--vec_factory", default="")
        if cmd == "run":
            p.add_argument("--spec", required=True)
            p.add_argument("--out", required=True)
        else:
            p.add_argument("--inbox", required=True)
            p.add_argument("--outbox", required=True)
            p.add_argument("--work", default="/tmp/aspire_serve")
            p.add_argument("--hours", type=float, default=12.0)
    p = sub.add_parser("send")
    p.add_argument("--batch", required=True)
    p.add_argument("--inbox", required=True)
    p.add_argument("--outbox", required=True)
    p.add_argument("--dest", required=True)
    p.add_argument("--name", default=None)
    p.add_argument("--wait_s", type=float, default=7200.0)
    a = ap.parse_args(argv)
    if a.cmd == "send":
        summ = send(a.batch, a.inbox, a.outbox, a.dest, a.name, a.wait_s)
        print(f"batch {summ['batch']} (latency {summ['latency_s']} s)")
        print_summary(summ) if "runs" in summ else print(json.dumps(summ, indent=1))
        return
    pool = ProgramPool(a.workers, env_kwargs=json.loads(a.env_kwargs), vec_factory=a.vec_factory or None,
                       warm="" if a.vec_factory else a.warm)
    try:
        if a.cmd == "run":
            print_summary(run_batch(a.spec, a.out, pool))
        else:
            serve(a.inbox, a.outbox, a.work, pool, a.hours)
    finally:
        pool.close()


if __name__ == "__main__":
    main()
