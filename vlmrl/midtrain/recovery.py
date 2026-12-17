"""Failed-grasp recovery labels for mid-training (docs/training/midtraining.md): the turns of collected episodes that
follow a missed grasp, relabelled with a generic recovery move and a truthful rationale.

A clone trained only on successful episodes never sees a missed grasp narrated, and its motion rationales learn that
closing the gripper means holding the object ("the gripper is closed on the bowl ... carry it over the plate") while
the bowl stays on the table. The straight-line expert misses grasps too, then carries nothing to the target: those
recorded states (their images and exact scene facts) get new labels instead, from the facts alone (no per-task code):

* gripper closed, nothing held (after the missed grasp): open the gripper, lifting a little (``reopen``);
* gripper open, nothing held, not yet over the object: go back to just above the goal object (``approach``);

then the normal data takes over (descend, grasp, ...). The rationale comes from the same templates
(``vlmrl.midtrain.reasoning``), now with the facts' truth: "the gripper is closed but empty; the bowl is ...".
"""
from __future__ import annotations

import numpy as np

LIFT = 5.0                 # cm the hand rises while it reopens
ABOVE = 8.0                # cm above the goal object's position a re-approach aims for
MAX_MOVE = 15.0


def _first_place_goal(facts: dict):
    for p in facts.get("predicates") or []:
        if p["pred"] in ("on", "in") and not p["ok"]:
            return p
    return None


def recovery_action(facts: dict, gripper_closed: bool) -> np.ndarray | None:
    """The recovery move (dx, dy, dz cm, grip: > 0 open) at a state after a missed grasp, or None when the state needs
    none (an object is held, every pick-and-place goal holds, or the hand is already over the object)."""
    if facts.get("held") is not None:
        return None
    p = _first_place_goal(facts)
    if p is None:
        return None
    obj = next((e for e in facts.get("entities") or [] if e["key"] == p["args"][0]), None)
    if obj is None:
        return None
    if gripper_closed:
        return np.array([0.0, 0.0, LIFT, 1.0])
    target = np.asarray(obj["offset"], float) + [0.0, 0.0, ABOVE]
    if np.hypot(target[0], target[1]) <= 3.0 and abs(target[2]) <= 4.0:
        return None
    n = np.linalg.norm(target)
    move = target * (MAX_MOVE / n) if n > MAX_MOVE else target
    return np.r_[move, 1.0]


def _obj_entity(facts: dict):
    p = _first_place_goal(facts)
    return next((e for e in facts.get("entities") or [] if p and e["key"] == p["args"][0]), None)


def missed(record: dict, t: int, look: int = 2) -> bool:
    """The expert's close at turn ``t`` missed: ``look`` turns later (the lift) nothing is held and the goal object has
    not come up (``lift`` < 1 cm). Right after a close the fingers can touch without both pads holding yet, so the
    verdict waits for the lift."""
    turns = record["turns"]
    k = min(t + look, len(turns) - 1) if t + 1 < len(turns) else None
    if k is None:
        return False
    f = turns[k]["extras"].get("facts") or {}
    obj = _obj_entity(f)
    return f.get("held") is None and obj is not None and obj["lift"] < 1.0


def missed_grasp_turns(record: dict) -> list[tuple[int, np.ndarray]]:
    """``(turn, recovery move)`` for the turns of an episode after its first missed grasp (``missed``), until
    something is held again."""
    turns = record["turns"]
    out, after_miss = [], False
    for t, tu in enumerate(turns):
        ex = tu["extras"]
        facts = ex.get("facts") or {}
        closed = float(ex.get("grip", -1.0)) > 0
        if after_miss:
            if facts.get("held") is not None:
                break
            a = recovery_action(facts, closed)
            if a is not None:
                out.append((t, a))
            continue
        a_exp = np.asarray(tu["action"], float)
        if a_exp[3] < 0 and not closed and missed(record, t):
            after_miss = True
    return out
