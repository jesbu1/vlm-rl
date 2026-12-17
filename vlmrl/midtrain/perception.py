"""Embodied perception targets from exact scene facts (paradigm M2 of ``docs/training/midtraining.md``), as
question-answer samples on the protocol's own agentview frames. They are separate samples, never inside the command
chain (EgoLAP: subtask / box / trace reasoning placed before the action hurt).

Kinds (generic: entities from the BDDL goal, no per-task text):

* ``point`` / ``box``: where a goal entity is in the image, in Qwen-VL's grounding format (coordinates 0-1000 of the
  image's width and height): ``[{"point_2d": [x, y], "label": "plate"}]``, ``[{"bbox_2d": [x0, y0, x1, y1], ...}]``;
* ``gripper``: the gripper's point;
* ``holding`` / ``touching``: is the gripper holding / touching an entity (yes / no);
* ``relation``: does a goal predicate hold (the bowl on the plate, the drawer open; yes / no);
* ``subgoal``: what the robot should do next for the task, in a few words (from the expert's next move);
* ``success``: is the task done (yes / no).
"""
from __future__ import annotations

import json

import numpy as np

from vlmrl.midtrain.reasoning import subgoal

KINDS = ("point", "box", "gripper", "holding", "touching", "relation", "subgoal", "success")
_PRED_Q = {"on": "Is the {a} on the {b}?", "in": "Is the {a} in the {b}?", "open": "Is the {a} open?",
           "close": "Is the {a} closed?", "turnon": "Is the {a} on?", "turnoff": "Is the {a} off?"}


def _k(v: float) -> int:
    return int(round(float(np.clip(v, 0.0, 1.0)) * 1000))


def _yn(b: bool) -> str:
    return "Yes." if b else "No."


def question(kind: str, facts: dict, instruction: str, move, gripper_closed: bool, rng) -> tuple[str, str] | None:
    """One ``(question, answer)`` of ``kind`` about a frame with these ``facts`` (``vlmrl.flexpi.facts``), or None when
    the frame has nothing for that kind (e.g. no entity with a box). ``move``: the expert's move from this frame (for
    ``subgoal``; None for a final frame)."""
    ents = facts.get("entities") or []
    pick = lambda xs: xs[int(rng.integers(len(xs)))] if xs else None
    if kind == "point":
        e = pick([e for e in ents if e.get("px") and e["kind"] != "region"])
        if e is None:
            return None
        q = pick([f"Point to the {e['name']} in the image.", f"Where is the {e['name']}? Answer with a point."])
        return (q + ' Answer as JSON: [{"point_2d": [x, y], "label": ...}], x and y from 0 to 1000.',
                json.dumps([{"point_2d": [_k(e["px"][0]), _k(e["px"][1])], "label": e["name"]}]))
    if kind == "box":
        e = pick([e for e in ents if e.get("box")])
        if e is None:
            return None
        b = e["box"]
        q = pick([f"Locate the {e['name']} in the image.", f"Give the bounding box of the {e['name']}."])
        return (q + ' Answer as JSON: [{"bbox_2d": [x0, y0, x1, y1], "label": ...}], coordinates from 0 to 1000.',
                json.dumps([{"bbox_2d": [_k(b[0]), _k(b[1]), _k(b[2]), _k(b[3])], "label": e["name"]}]))
    if kind == "gripper":
        u, v = facts["hand_px"]
        if not (0 <= u <= 1 and 0 <= v <= 1):
            return None
        q = pick(["Point to the robot's gripper in the image.", "Where is the gripper? Answer with a point."])
        return (q + ' Answer as JSON: [{"point_2d": [x, y], "label": ...}], x and y from 0 to 1000.',
                json.dumps([{"point_2d": [_k(u), _k(v)], "label": "gripper"}]))
    if kind in ("holding", "touching"):
        objs = [e for e in ents if e["kind"] == "object"] if kind == "holding" else ents
        yes = [e for e in objs if (e["grasped"] if kind == "holding" else e["contact"])]
        no = [e for e in objs if e not in yes]
        e = pick(yes) if yes and (not no or rng.random() < 0.5) else pick(no)
        if e is None:
            return None
        noun = e["name"] if e["kind"] != "region" else e.get("phrase", e["name"])
        q = (f"Is the robot's gripper holding the {noun}? Answer yes or no." if kind == "holding" else
             f"Are the gripper's fingers touching the {noun}? Answer yes or no.")
        return q, _yn(e in yes)
    if kind == "relation":
        p = pick(facts.get("predicates") or [])
        if p is None:
            return None
        names = {e["key"]: (e["name"] if e["kind"] != "region" else e.get("phrase", e["name"])) for e in ents}
        a = names.get(p["args"][0], p["args"][0])
        b = names.get(p["args"][1], p["args"][1]) if len(p["args"]) > 1 else ""
        return _PRED_Q[p["pred"]].format(a=a, b=b) + " Answer yes or no.", _yn(p["ok"])
    if kind == "subgoal":
        if move is None:
            return None
        return (f"The robot's task: {instruction}. What should it do next? Answer in a few words.",
                subgoal(facts, move, gripper_closed).capitalize() + ".")
    if kind == "success":
        return (f"The robot's task: {instruction}. Is the task done? Answer yes or no.", _yn(facts.get("success")))
    raise ValueError(kind)
