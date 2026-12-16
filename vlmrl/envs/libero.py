"""LIBERO with Flex-π as the low-level controller: the VLM sends turn-level hand moves and Flex-π's steered action
chunks execute them in the real simulator (``vlmrl.flexpi.server``, in Flex-π's own environment, over HTTP).

Each turn the VLM sees the agentview camera (upright, 256x256) and a line of text (the gripper's state and how far
the hand moved last turn) and replies with a move ``{"dx": ..., "dy": ..., "dz": ..., "grip": "open|close"}`` in
centimetres in the image's frame: +dx right, +dy away from the camera, +dz up. The hand goes there with the gripper
as it was, then the gripper opens or closes. Flex-π fills in everything else (orientation, the exact path), steered
onto the move (``vlmrl.flexpi.steer``). No per-task code: tasks are ``"suite:task_id"`` names.

Start states: ``train_start="demo"`` draws a training task's hdf5 demonstration (its initial scene; its waypoints are
the expert for ``bc_steps``), ``"init"`` the benchmark's start states (evaluation; held-out tasks are zero-shot).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from vlmrl.envs.base import EnvBundle
from vlmrl.envs.metaworld import _COMPACT_GRIP, _COMPACT_REL


class LiberoTextInterface:
    def __init__(self, max_delta: float = 15.0, include_state: bool = True, object_text: bool = False,
                 reason: bool = False):
        """``object_text``: every turn, where the task's goal objects are relative to the hand (LIBERO's object-state
        observation, for the objects of the BDDL goal), in the move frame. ``reason``: ask for a short reason before
        each move (the move is the reply's last JSON object)."""
        self.max_delta, self.include_state, self.object_text = max_delta, include_state, object_text
        self.reason = reason

    def system_prompt(self, start_state):
        how = ("Each turn, first say in a sentence or two what the gripper should do next and why, then give how far "
               "to move it, in centimeters, as JSON, for example " if self.reason else
               "Each turn, reply with only how far to move the gripper, in centimeters, as JSON, for example ")
        return ("You control a robot arm with a two-finger gripper above a table, seen from a camera in front of it. "
                f"Task: {start_state['instruction']}. " + how +
                '{"dx": 3.0, "dy": -2.0, "dz": -1.0, "grip": "open"}. These are changes, not positions: in the image, '
                "+dx moves the gripper to the right, +dy away from the camera, +dz up. "
                f"At most {self.max_delta:g} cm per turn. "
                '"grip": "close" closes the gripper after the move, "open" opens it.' +
                (" Each turn you are told where the task's objects are relative to the gripper, in the same dx/dy/dz "
                 "directions as the moves." if self.object_text else ""))

    def observation_message(self, obs, turn, last, parse_error):
        from PIL import Image
        text = "No valid move last turn. " if parse_error else ""
        if self.include_state and obs.state is not None:
            text += f"Gripper: {'open' if obs.state[3] > 0.5 else 'closed'}. "
            m = (obs.extras or {}).get("moved")
            if m is not None and turn > 0:
                text += f"Last move: dx={m[0]:+.1f}, dy={m[1]:+.1f}, dz={m[2]:+.1f}. "
        if self.object_text:
            for o in (obs.extras or {}).get("objects") or []:
                d = o["offset"]
                text += f"{o['name'].capitalize()}: dx={d[0]:+.1f}, dy={d[1]:+.1f}, dz={d[2]:+.1f}. "
        return [{"type": "image", "image": Image.fromarray(np.asarray(obs.image))}, {"type": "text", "text": text + "Move:"}]

    def parse_action(self, text):
        objs = __import__("re").findall(r"\{[^{}]*\}", text or "")
        if objs:
            text = objs[-1]
        vals = [m.group(1) if (m := _COMPACT_REL[q].search(text or "")) else None for q in ("x", "y", "z")]
        g = _COMPACT_GRIP.search(text or "")
        if all(v is None for v in vals) and not g:
            return None
        grip = 0.0
        if g:
            w = g.group(1).lower()
            grip = -1.0 if w.startswith("clos") else 1.0 if w == "open" else float(w)
        a = np.array([float(v) if v is not None else 0.0 for v in vals] + [grip])
        return a if np.all(np.isfinite(a)) else None

    def format_action(self, a) -> str:
        a = np.asarray(a, float)
        return f'{{"dx": {a[0]:.1f}, "dy": {a[1]:.1f}, "dz": {a[2]:.1f}, "grip": "{"close" if a[3] < 0 else "open"}"}}'

    def noop_action(self):
        return np.zeros(4)


def parse_tasks(names: Sequence[str]) -> list[tuple[str, int]]:
    """``["libero_goal:0", "libero_goal:1-4"]`` -> [(suite, task_id), ...]."""
    out = []
    for n in names:
        suite, ids = str(n).split(":")
        lo, _, hi = ids.partition("-")
        out += [(suite, i) for i in range(int(lo), int(hi or lo) + 1)]
    return out


class TaskStarts:
    """Start states over tasks: ``mode="demo"`` the tasks' demonstrations' initial scenes, ``"init"`` the benchmark's
    start states (``n`` per task)."""

    def __init__(self, tasks: Sequence[tuple[str, int]], instructions: dict, mode: str = "init", n: int = 50,
                 controller: str | None = None, balanced: bool = False):
        """``controller``: execute these episodes' moves with another controller than the server's (e.g.
        ``straight`` for cheap expert episodes). ``balanced``: the tasks in turn (the same number of episodes each, for
        evaluation) instead of at random."""
        self.tasks, self.instructions, self.mode, self.n, self.controller = list(tasks), instructions, mode, n, controller
        self.balanced = balanced
        self.env_names = [f"{s}:{t}" for s, t in self.tasks]
        self.weights: dict[str, float] | None = None

    def sample(self, n, rng):
        p = None
        if self.weights:
            w = np.array([self.weights.get(e, 1.0) for e in self.env_names], float)
            p = w / w.sum()
        out = []
        order = np.arange(n) % len(self.tasks) if self.balanced else rng.choice(len(self.tasks), size=n, p=p)
        for i in order:
            suite, tid = self.tasks[int(i)]
            out.append({"suite": suite, "task_id": tid, self.mode: int(rng.integers(self.n)),
                        "env_name": f"{suite}:{tid}", "instruction": self.instructions[f"{suite}:{tid}"],
                        **({"controller": self.controller} if self.controller else {})})
        return out


@dataclass
class LiberoConfig:
    url: str = "http://localhost:8765"
    server_group: str = "default"      # the server's client group: runs sharing a server need different ones (a
                                       # reset ends the other sessions of its group)
    train_tasks: list = field(default_factory=lambda: ["libero_goal:0-6"])
    eval_tasks: list = field(default_factory=lambda: ["libero_goal:7-9"])
    eval_split: str = "test"           # test = eval_tasks (held out, zero-shot) | train = train_tasks
    train_start: str = "demo"          # demo | init
    max_turns: int = 24
    max_delta: float = 15.0
    include_state: bool = True
    object_text: bool = False          # the task's goal objects relative to the hand every turn
    reason: bool = False               # a short reason before each move (the trainer logs reason_frac / reason_chars)
    bc_controller: str | None = "straight"   # behaviour cloning's expert episodes: LIBERO's controller straight at the
                                             # waypoints (no Flex-π calls); None = the server's controller


def make_libero(role: str = "train", **kwargs) -> EnvBundle:
    """``env=libero``: the bundle over a running ``vlmrl.flexpi.server``. Every keyword is a ``LiberoConfig`` field;
    ``role`` is accepted for symmetry with the WAM env (both roles are the real simulator here)."""
    from vlmrl.envs.remote import Client, RemoteVecEnv
    cfg = LiberoConfig(**kwargs)
    train, held = parse_tasks(cfg.train_tasks), parse_tasks(cfg.eval_tasks)
    instr = Client(cfg.url).call("/tasks", {"tasks": [list(t) for t in train + held]})["instructions"]

    class Env(RemoteVecEnv):
        """``expert_move(k)``: the demonstration expert's move for slot k, fetched for every slot at once per step."""
        _moves, _n = None, 0

        def reset(self, start_states):
            self._moves, self._n = None, len(start_states)
            return super().reset(start_states)

        def step(self, ids, actions):
            self._moves = None
            return super().step(ids, actions)

        def expert(self, ids):
            return self.client.call("/env/expert", {"ids": [int(i) for i in ids], "session": self.session})["actions"]

        def expert_move(self, k):
            if self._moves is None:
                self._moves = self.expert(range(self._n))
            return self._moves[k]

    eval_tasks = held if cfg.eval_split == "test" else train
    return EnvBundle(make_vec_env=lambda: Env(cfg.url, group=cfg.server_group),
                     interface=LiberoTextInterface(cfg.max_delta, cfg.include_state, cfg.object_text, cfg.reason),
                     train_sampler=TaskStarts(train, instr, cfg.train_start),
                     eval_sampler=TaskStarts(eval_tasks, instr, "init", balanced=True), max_turns=cfg.max_turns,
                     expert=lambda env, k: env.expert_move(k),
                     bc_sampler=TaskStarts(train, instr, "demo", controller=cfg.bc_controller))
