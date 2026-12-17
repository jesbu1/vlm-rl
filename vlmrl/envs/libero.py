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


REASON = ("none", "always", "when_needed", "motion", "locate")
SCENE_NOTES = (" To pick something up: open the gripper, move above it, lower until the fingers are around it, close "
               "the gripper, then lift. To put it somewhere: carry it above the place, lower it, then open the gripper.")


def _where(name: str, d) -> str:
    """'the bowl is 12 cm away, to the right and below' from a move-frame offset (cm)."""
    d = np.asarray(d, float)
    parts = [w for v, (pos, neg) in zip(d, (("to the right", "to the left"), ("farther from the camera",
                                                                             "nearer the camera"), ("above", "below")))
             if abs(v) >= 2.0 for w in [pos if v > 0 else neg]]
    where = (", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]) if parts else \
        "right at the gripper"
    return f"the {name} is {np.linalg.norm(d):.0f} cm away, {where}"


class LiberoTextInterface:
    def __init__(self, max_delta: float = 15.0, include_state: bool = True, object_text: bool = False,
                 reason: str = "none", scene_notes: bool = False):
        """``object_text``: every turn, where the task's goal objects are relative to the hand (LIBERO's object-state
        observation, for the objects of the BDDL goal), in the move frame. ``reason``: ``always`` one or two sentences
        before every move; ``when_needed`` (think when needed) a bare move, or a short reason first when it helps (the
        start, a grip change, a move that made no progress). Expert replies (behaviour cloning) carry templated
        reasons from the goal objects' offsets and the gripper (``expert_reply``; no per-task text). ``scene_notes``:
        how picking and placing go. ``motion``: EgoLAP-style motion-level reasoning before every move (what the gripper
        holds or touches and where the objects are, the change the move must make, the hand motion in words;
        ``vlmrl.midtrain.reasoning``), its expert replies templated from the server's scene facts (``facts``)."""
        assert reason in REASON, reason
        self.max_delta, self.include_state, self.object_text = max_delta, include_state, object_text
        self.reason, self.scene_notes = reason, scene_notes

    def system_prompt(self, start_state):
        how = {"none": "Each turn, reply with only how far to move the gripper, in centimeters, as JSON, for example ",
               "always": "Each turn, first write one or two short sentences: where the gripper and the task's objects "
                         "are, and what the gripper should do next. Then, on the last line, give how far to move the "
                         "gripper, in centimeters, as JSON, for example ",
               "when_needed": "Each turn, reply with how far to move the gripper, in centimeters, as JSON, for "
                              "example ",
               "motion": "Each turn, first write three short sentences: what the gripper holds or touches and where "
                         "the task's objects are relative to it, what the next move has to change for the task, and "
                         "how the hand moves to do it. Then, on the last line, give how far to move the gripper, in "
                         "centimeters, as JSON, for example ",
               "locate": "Each turn, first point to what the gripper goes for next in the image (the task's object "
                         "until it is held, then where it has to go), as JSON {\"point_2d\": [x, y], \"label\": ...} "
                         "with x and y from 0 to 1000. Then, on the last line, give how far to move the gripper, in "
                         "centimeters, as JSON, for example "}[self.reason]
        when = (" When it helps (at the start, before closing or opening the gripper, or when the last move made no "
                "progress), first write one or two short sentences: where the gripper and the task's objects are, and "
                "what the gripper should do next; then the JSON on the last line."
                if self.reason == "when_needed" else "")
        return ("You control a robot arm with a two-finger gripper above a table, seen from a camera in front of it. "
                f"Task: {start_state['instruction']}." + (SCENE_NOTES if self.scene_notes else "") + " " + how +
                '{"dx": 3.0, "dy": -2.0, "dz": -1.0, "grip": "open"}. These are changes, not positions: in the image, '
                "+dx moves the gripper to the right, +dy away from the camera, +dz up. "
                f"At most {self.max_delta:g} cm per turn. "
                '"grip": "close" closes the gripper after the move, "open" opens it.' + when +
                (" Each turn you are told where the task's objects are relative to the gripper, in the same dx/dy/dz "
                 "directions as the moves." if self.object_text else ""))

    def rationale(self, a, obs) -> str:
        """A templated reason for the expert's move ``a`` at ``obs``: where the goal objects are, the gripper, and the
        next step implied by the move (approach, grasp, carry, release)."""
        ex = obs.extras or {}
        objs = ex.get("objects") or []
        is_open = obs.state is None or obs.state[3] > 0.5
        a = np.asarray(a, float)
        closes, opens = a[3] < 0 and is_open, a[3] > 0 and not is_open
        names = [o["name"] for o in objs]
        obj, tgt = (names + [None, None])[:2]
        bits = [_where(o["name"], o["offset"]) for o in objs]
        say = (("; ".join(bits)).capitalize() + ". ") if bits else ""
        say += f"The gripper is {'open' if is_open else 'closed'}. "
        if closes:
            nxt = f"close it on the {obj}" if obj else "close it"
        elif opens:
            nxt = f"open it to release the {obj}" + (f" on the {tgt}" if tgt else "") if obj else "open it"
        elif not is_open:
            nxt = f"carry the {obj} toward the {tgt}" if obj and tgt else "move on holding it"
        else:
            nxt = f"move the open gripper to the {obj}" if obj else "move on"
        down, up = a[2] < -2.0, a[2] > 2.0
        return say + "Next: " + nxt + (", going down" if down else ", going up" if up else "") + "."

    def needs_reason(self, a, obs) -> bool:
        """``when_needed``'s events: the episode's start, a grip change, a last move that made no progress."""
        ex = obs.extras or {}
        m = ex.get("moved")
        if m is None or ex.get("steps", 1) == 0:
            return True
        is_open = obs.state is None or obs.state[3] > 0.5
        if (a[3] < 0 and is_open) or (a[3] > 0 and not is_open):
            return True
        return float(np.linalg.norm(np.asarray(m, float))) < 1.0

    def motion_rationale(self, a, obs) -> str:
        """``reason=motion``'s templated reason for the expert's move from the scene facts (``extras["facts"]``; the
        ``always`` reason without them). The gripper's state is the commanded one (``extras["grip"]``: an object held
        between the fingers can leave them more than half open)."""
        from vlmrl.midtrain.reasoning import motion_rationale, seed_of
        ex = obs.extras or {}
        if not ex.get("facts"):
            return self.rationale(a, obs)
        closed = float(ex["grip"]) > 0 if ex.get("grip") is not None else not (obs.state is None or obs.state[3] > 0.5)
        return motion_rationale(a, ex["facts"], closed, seed_of(ex.get("instruction"), ex.get("steps"),
                                                                 np.round(np.asarray(a, float), 1).tolist()))

    @property
    def states_point(self) -> bool:
        return self.reason == "locate"

    def point_estimate(self, text):
        """``reason=locate``: the (x, y) point a reply states, as fractions of the image (None if unreadable)."""
        import re
        m = re.search(r'"point_2d"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', text or "")
        return (float(m.group(1)) / 1000.0, float(m.group(2)) / 1000.0) if m else None

    def point_truth(self, obs):
        """The goal entity a ``locate`` reply should point to at ``obs`` (its scene facts needed), or None."""
        from vlmrl.midtrain.reasoning import locate_target
        ex = obs.extras or {}
        if not ex.get("facts"):
            return None
        closed = float(ex["grip"]) > 0 if ex.get("grip") is not None else False
        return locate_target(ex["facts"], np.r_[0.0, 0.0, 0.0, -1.0 if closed else 1.0], closed)

    def expert_reply(self, a, obs) -> str:
        move = self.format_action(a)
        if self.reason == "motion":
            return self.motion_rationale(a, obs) + "\n" + move
        if self.reason == "locate":
            from vlmrl.midtrain.reasoning import locate_reply
            ex = obs.extras or {}
            closed = float(ex["grip"]) > 0 if ex.get("grip") is not None else False
            pt = locate_reply(a, ex["facts"], closed) if ex.get("facts") else None
            return (pt + "\n" + move) if pt else move
        if self.reason == "always":
            return self.rationale(a, obs) + "\n" + move
        if self.reason == "when_needed" and self.needs_reason(np.asarray(a, float), obs):
            # with scene facts, the facts' rationale (the same as ``motion``'s, recovery moves included): a short reason
            # at the episode's decision points only, never contradicting the facts; else the plain one
            return self.motion_rationale(a, obs) + "\n" + move
        return move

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
                 controller: str | None = None, balanced: bool = False, extra: dict | None = None):
        """``n``: start states per task (``demo``: demonstrations 0..n-1; the probes keep 45-49 out of training, so
        training samplers use ``LiberoConfig.train_demos``). ``controller``: execute these episodes' moves with another
        controller than the server's (e.g. ``straight`` for cheap expert episodes). ``balanced``: the tasks in turn (the
        same number of episodes each, for evaluation) instead of at random. ``extra``: more start-state keys (the
        server's options, e.g. ``all_goals``, ``facts``)."""
        self.tasks, self.instructions, self.mode, self.n, self.controller = list(tasks), instructions, mode, n, controller
        self.balanced, self.extra = balanced, dict(extra or {})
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
                        **({"controller": self.controller} if self.controller else {}), **self.extra})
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
    domain: str = "S"                  # the visual domain the server renders (vlmrl.flexpi.domain); checked per start
    reason: str = "none"               # none | always (a reason before every move) | when_needed (LiberoTextInterface)
    scene_notes: bool = False          # how picking and placing go, in the system prompt
    bc_controller: str | None = "straight"   # behaviour cloning's expert episodes: LIBERO's controller straight at the
                                             # waypoints (no Flex-π calls); None = the server's controller
    train_demos: int = 45              # training starts (train_start=demo, behaviour cloning) use demonstrations
                                       # 0..train_demos-1 only: 45-49 stay held out for the probes
    all_goal_objects: bool = False     # object lines for every goal entity (also a drawer's region, the stove: only
                                       # tasks with open / close / turnon goals change), as the mid-training data has
    facts: bool = False                # ask the server for exact scene facts (extras["facts"]; reason=motion's expert
                                       # replies need them; never shown to the policy)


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
            return super().reset([{**st, "domain": cfg.domain} for st in start_states])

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
    extra = {**({"all_goals": True} if cfg.all_goal_objects else {}), **({"facts": True} if cfg.facts else {})}
    n_train = cfg.train_demos if cfg.train_start == "demo" else 50
    return EnvBundle(make_vec_env=lambda: Env(cfg.url, group=cfg.server_group),
                     interface=LiberoTextInterface(cfg.max_delta, cfg.include_state, cfg.object_text, cfg.reason,
                                                   cfg.scene_notes),
                     train_sampler=TaskStarts(train, instr, cfg.train_start, n=n_train, extra=extra),
                     eval_sampler=TaskStarts(eval_tasks, instr, "init", balanced=True, extra=extra),
                     max_turns=cfg.max_turns, expert=lambda env, k: env.expert_move(k),
                     bc_sampler=TaskStarts(train, instr, "demo", n=cfg.train_demos, controller=cfg.bc_controller,
                                           extra=extra))
