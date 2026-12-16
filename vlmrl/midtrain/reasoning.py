"""EgoLAP-style motion-level reasoning for LIBERO moves, templated from exact simulator facts
(``vlmrl.flexpi.facts``; Zha et al. 2026, "Learning from egocentric human data through language-action reasoning").

A rationale has three sentences and then the command (the protocol's JSON move):

1. **the scene, as it bears on the hand**: what the gripper holds or touches, and where the goal's object (and, when
   carrying, its target) is relative to the gripper;
2. **the change the next move must make**: grasp, lift, carry, lower, release, pull a drawer open, switch the stove
   on, ..., chosen from the goal predicates, the gripper and the move;
3. **the hand motion in words**: the move's dominant directions and the gripper, without its magnitudes (EgoLAP's
   rationales do not copy the command's numbers; the JSON after them does).

Everything is generic: the entities and the change come from the task's BDDL goal (``on`` / ``in`` / ``open`` /
``close`` / ``turnon`` / ``turnoff``), the relations from the facts; no per-task text. The rationale is conditioned on
the expert's move (as EgoLAP's labels are: the true action is an input to the labeler) and on the scene facts the
policy never sees. Phrasings vary by a seed (several per sentence).
"""
from __future__ import annotations

import zlib

import numpy as np

_PLACE = {"on": "on", "in": "in"}
_INTO = {"on": "onto", "in": "into"}
_UNARY = ("open", "close", "turnon", "turnoff")
_STATE_BEFORE = {"open": "closed", "close": "open", "turnon": "off", "turnoff": "on"}


def _pick(options, rng):
    return options[int(rng.integers(len(options)))]


def relation(offset, small: float = 1.5) -> str:
    """Where a point is relative to the gripper, from its move-frame offset (cm): 'about 12 cm away: to the right and
    below', 'right at the gripper'."""
    d = np.asarray(offset, float)
    words = (("to the right", "to the left"), ("farther from the camera", "nearer the camera"), ("above", "below"))
    parts = []
    for v, (pos, neg) in sorted(zip(d, words), key=lambda x: -abs(x[0])):
        if abs(v) >= small:
            parts.append(("a little " if abs(v) < 4.0 else "") + (pos if v > 0 else neg))
    if not parts:
        return "right at the gripper"
    where = ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]
    return f"about {np.linalg.norm(d):.0f} cm away: {where}"


def motion_words(move, closes: bool, opens: bool, holding: bool, rng) -> str:
    """The move's direction in words (dominant component first, the rest as 'a little ...'), and the gripper."""
    d = np.asarray(move, float)[:3]
    words = (("right", "left"), ("away from the camera", "toward the camera"), ("up", "down"))
    comp = sorted([(abs(v), pos if v > 0 else neg) for v, (pos, neg) in zip(d, words) if abs(v) >= 1.0], reverse=True)
    if not comp:
        head = _pick(["Keep the hand where it is", "Hold the hand in place"], rng)
    elif len(comp) == 1:
        head = _pick([f"Move the hand straight {comp[0][1]}", f"Move the hand {comp[0][1]}"], rng)
    elif comp[0][0] >= 2.5 * comp[1][0]:
        head = f"Move the hand mostly {comp[0][1]}, a little {comp[1][1]}"
        if len(comp) > 2:
            head += f" and {comp[2][1]}"
    else:
        head = f"Move the hand {comp[0][1]} and {comp[1][1]}"
        if len(comp) > 2:
            head += f", a little {comp[2][1]}"
    if closes:
        tail = _pick([", then close the gripper", ", then close the fingers"], rng)
    elif opens:
        tail = _pick([", then open the gripper", ", then open the fingers"], rng)
    elif holding:
        tail = _pick([", keeping the gripper closed", ", still holding it"], rng)
    else:
        tail = _pick([", with the gripper open", ", keeping the gripper open"], rng)
    return head + tail + "."


def _ent(facts, key):
    return next((e for e in facts.get("entities") or [] if e["key"] == key), None)


def _horiz(v) -> float:
    return float(np.hypot(v[0], v[1]))


def active_goal(facts: dict, move, holding_key: str | None):
    """The goal predicate the move works on: the one about the held object; else, among the unsatisfied ones, the one
    whose first entity the hand gets closest to after the move (BDDL order breaks ties); else the last satisfied one
    (the task is done). Returns the predicate dict or None."""
    preds = facts.get("predicates") or []
    if not preds:
        return None
    if holding_key is not None:
        for p in preds:
            if p["pred"] in _PLACE and p["args"][0] == holding_key:
                return p
    todo = [p for p in preds if not p["ok"]]
    if not todo:
        return preds[-1]
    d = np.asarray(move, float)[:3]

    def dist(p):
        e = _ent(facts, p["args"][0])
        return np.linalg.norm(np.asarray(e["offset"], float) - d) if e is not None else np.inf
    return min(todo, key=lambda p: (round(dist(p), 0), preds.index(p)))


def phase(facts: dict, move, gripper_closed: bool):
    """(predicate, phase, held entity) for the move: phases ``approach``, ``align``, ``descend``, ``grasp``,
    ``reopen``, ``lift``, ``carry``, ``lower``, ``release``, ``retreat`` (pick and place) and ``reach``, ``grip``,
    ``actuate``, ``letgo``, ``retreat`` (open / close / turn on / turn off), ``done`` when every goal holds."""
    a = np.asarray(move, float)
    closes, opens = a[3] < 0 and not gripper_closed, a[3] > 0 and gripper_closed
    held = facts.get("held")
    p = active_goal(facts, a, held)
    if p is None:
        return None, "none", held
    if all(q["ok"] for q in facts.get("predicates") or []) and not (held and opens):
        return p, "done", held
    if p["pred"] in _PLACE:
        obj, tgt = _ent(facts, p["args"][0]), _ent(facts, p["args"][1])
        holding = held == p["args"][0] or (gripper_closed and obj is not None and obj["contact"])
        if holding:
            if opens:
                return p, "release", held
            g = np.asarray(tgt["offset"]) - np.asarray(obj["offset"]) if tgt is not None and obj else np.zeros(3)
            after = _horiz(g - a[:3])                    # the object moves with the hand
            if a[2] > 2.0 and obj is not None and obj["lift"] < 4.0 and _horiz(g) > 4.0:
                return p, "lift", held
            if after > 3.0 or a[2] >= -1.0:
                return p, "carry", held
            return p, "lower", held
        if p["ok"]:
            return p, "retreat", held
        if closes:
            return p, "grasp", held
        if gripper_closed:
            return p, "reopen", held
        if obj is not None and _horiz(np.asarray(obj["offset"]) - a[:3]) > 3.0:     # not over it after the move
            return p, "approach", held
        return p, ("descend" if a[2] < -1.0 else "align"), held
    ent = _ent(facts, p["args"][0])
    if p["ok"]:
        return p, ("letgo" if opens else "retreat"), held
    if closes:
        return p, "grip", held
    if opens:
        return p, "letgo", held
    if gripper_closed or (ent is not None and ent["contact"]):
        return p, "actuate", held
    return p, "reach", held


def _state_sentence(facts, p, ph, gripper_closed, rng) -> str:
    held = _ent(facts, facts.get("held")) if facts.get("held") else None
    if p is None:
        return "The gripper is " + ("closed." if gripper_closed else "open.")
    if p["pred"] in _PLACE:
        obj, tgt = _ent(facts, p["args"][0]), _ent(facts, p["args"][1])
        on = _PLACE[p["pred"]]
        if ph in ("lift", "carry", "lower", "release") and obj is not None:
            where = "off the table" if obj["lift"] > 2.0 else "still where it was"
            s = _pick([f"The gripper is closed on the {obj['name']}, {where}.",
                       f"The {obj['name']} is held between the closed fingers, {where}."], rng)
            if tgt is not None:
                s += f" The {tgt['name']} is {relation(tgt['offset'])}."
            return s
        if ph in ("retreat", "done") and obj is not None and tgt is not None:
            return _pick([f"The {obj['name']} is {on} the {tgt['name']} and the gripper is open.",
                          f"The gripper is open and the {obj['name']} now rests {on} the {tgt['name']}."], rng)
        if obj is None:
            return "The gripper is " + ("closed." if gripper_closed else "open.")
        if obj["contact"] and not gripper_closed:
            return _pick([f"The open fingers touch the {obj['name']} but do not hold it.",
                          f"The open gripper is against the {obj['name']}, not holding it."], rng)
        state = "closed but empty" if gripper_closed else "open and empty"
        if held is not None and held["key"] != obj["key"]:
            state = f"holding the {held['name']}"
        s = _pick([f"The gripper is {state}; the {obj['name']} is {relation(obj['offset'])}.",
                   f"Seen from the gripper, which is {state}, the {obj['name']} is {relation(obj['offset'])}."], rng)
        done = [q for q in facts.get("predicates") or [] if q["ok"] and q["pred"] in _PLACE and q is not p]
        if done:
            a_, b_ = _ent(facts, done[0]["args"][0]), _ent(facts, done[0]["args"][1])
            if a_ is not None and b_ is not None:
                s += f" The {a_['name']} is already {_PLACE[done[0]['pred']]} the {b_['name']}."
        return s
    ent = _ent(facts, p["args"][0])
    if ent is None:
        return "The gripper is " + ("closed." if gripper_closed else "open.")
    state = _STATE_BEFORE[p["pred"]] if not p["ok"] else {"open": "open", "close": "closed", "turnon": "on",
                                                            "turnoff": "off"}[p["pred"]]
    grip = "closed" if gripper_closed else "open"
    if ent["contact"]:
        return _pick([f"The {ent['phrase']} is {state} and the {grip} gripper is against it.",
                      f"The {grip} gripper touches the {ent['phrase']}, which is {state}."], rng)
    return _pick([f"The {ent['phrase']} is {state}; seen from the {grip} gripper, it is {relation(ent['offset'])}.",
                  f"The gripper is {grip}; the {ent['phrase']}, still {state}, is {relation(ent['offset'])}."], rng)


def _change_sentence(facts, p, ph, rng) -> str:
    if p is None or ph == "none":
        return "The move continues the task."
    if ph == "done":
        return _pick(["The task's goal is reached, so the hand should move clear.",
                      "Everything the task asks for is done; the gripper should move away."], rng)
    if p["pred"] in _PLACE:
        obj, tgt = _ent(facts, p["args"][0]), _ent(facts, p["args"][1])
        o, t = (obj or {}).get("name", "object"), (tgt or {}).get("name", "target")
        on, into = _PLACE[p["pred"]], _INTO[p["pred"]]
        return _pick({
            "approach": [f"The {o} has to be picked up first, so the open gripper should get above it.",
                         f"To pick up the {o}, the gripper first has to be right over it."],
            "align": [f"The gripper has to line up with the {o} before going down to it.",
                      f"The fingers must be centred on the {o} before the grasp."],
            "descend": [f"The open fingers have to come down around the {o} to grasp it.",
                        f"Lowering the open fingers around the {o} sets up the grasp."],
            "grasp": [f"The fingers are around the {o}, so closing them will grip it.",
                      f"Closing the fingers now will hold the {o}."],
            "reopen": [f"The gripper has to open again before it can grasp the {o}.",
                       f"The fingers must open before they can close on the {o}."],
            "lift": [f"It has to be lifted clear of the table before it can be carried to the {t}.",
                     f"The {o} must come up off the table before it moves toward the {t}."],
            "carry": [f"It has to be carried over the {t}.", f"The {o} must be brought above the {t}."],
            "lower": [f"It is over the {t} and has to come down {into} it.",
                      f"The {o} has to be lowered {into} the {t}."],
            "release": [f"Opening the fingers here leaves the {o} {on} the {t}.",
                        f"Letting go now will set the {o} {on} the {t}."],
            "retreat": [f"The {o} is {on} the {t}, so the gripper should move clear of it.",
                        f"With the {o} {on} the {t}, the hand should back away."],
        }[ph], rng)
    ent = _ent(facts, p["args"][0])
    e = (ent or {}).get("phrase", "fixture")
    part = "knob" if p["pred"] in ("turnon", "turnoff") else "handle"
    verb = {"open": ("pulled open", "Pulling it opens"), "close": ("pushed shut", "Pushing it shuts"),
            "turnon": ("switched on", "Turning its knob switches on"),
            "turnoff": ("switched off", "Turning its knob switches off")}[p["pred"]]
    return _pick({
        "reach": [f"The {e} has to be {verb[0]}, so the gripper must first reach it.",
                  f"To get the {e} {verb[0]}, the hand has to get to it first."],
        "grip": [f"Closing the fingers on its {part} lets the gripper move the {e}.",
                 f"The fingers have to close on the {e}'s {part}."],
        "actuate": [f"{verb[1]} the {e}.", f"The {e} has to be {verb[0]} now."],
        "letgo": [f"Opening the fingers lets go of the {e}.", f"The gripper lets go of the {e} now."],
        "retreat": [f"The {e} is {verb[0].split()[-1]}, so the hand should move clear.",
                    f"With the {e} {verb[0].split()[-1]}, the gripper should back away."],
    }[ph], rng)


def motion_rationale(move, facts: dict, gripper_closed: bool, seed: int = 0) -> str:
    """The three sentences for the expert's ``move`` (dx, dy, dz cm in the move frame, grip: < 0 close, > 0 open)
    from the scene ``facts`` (``vlmrl.flexpi.facts.scene_facts``) and the commanded gripper state."""
    rng = np.random.default_rng(seed)
    a = np.asarray(move, float)
    p, ph, held = phase(facts, a, gripper_closed)
    closes, opens = a[3] < 0 and not gripper_closed, a[3] > 0 and gripper_closed
    s1 = _state_sentence(facts, p, ph, gripper_closed, rng)
    s2 = _change_sentence(facts, p, ph, rng)
    s3 = motion_words(a, closes, opens, gripper_closed and not opens, rng)
    return " ".join([s1, s2, s3])


def seed_of(*parts) -> int:
    """A stable seed from any values (instruction, step, ...)."""
    return zlib.crc32("|".join(map(str, parts)).encode())


def locate_target(facts: dict, move, gripper_closed: bool) -> dict | None:
    """The goal entity the move heads for (``reason=locate``'s point): the object until it is held, then its target;
    the entity of an ``open`` / ``close`` / ``turnon`` / ``turnoff`` goal; None when the task is done."""
    p, ph, _ = phase(facts, np.asarray(move, float), gripper_closed)
    if p is None or ph == "done":
        return None
    if p["pred"] in _PLACE:
        held = ph in ("lift", "carry", "lower", "release", "retreat")
        return _ent(facts, p["args"][1] if held else p["args"][0])
    return _ent(facts, p["args"][0])


def locate_reply(move, facts: dict, gripper_closed: bool) -> str | None:
    """``{"point_2d": [x, y], "label": ...}`` (Qwen-VL's 0-1000 image coordinates) of ``locate_target``, or None
    when it is out of view or there is none."""
    import json
    e = locate_target(facts, move, gripper_closed)
    if e is None or not e.get("px"):
        return None
    x, y = (int(round(float(np.clip(v, 0, 1)) * 1000)) for v in e["px"])
    return json.dumps({"point_2d": [x, y], "label": e["name"] if e["kind"] != "region" else e["phrase"]})


def subgoal(facts: dict, move, gripper_closed: bool) -> str:
    """The next subgoal in words (M2's perception target), from the same phase logic: 'pick up the black bowl',
    'put the black bowl on the plate', 'open the top drawer of the wooden cabinet', 'the task is done'."""
    p, ph, _ = phase(facts, np.asarray(move, float), gripper_closed)
    if p is None or ph == "done":
        return "the task is done"
    if p["pred"] in _PLACE:
        o, t = (_ent(facts, p["args"][0]) or {}).get("name"), (_ent(facts, p["args"][1]) or {}).get("name")
        if ph in ("approach", "align", "descend", "grasp", "reopen"):
            return f"pick up the {o}"
        if ph == "retreat":
            return f"move away from the {o}"
        return f"put the {o} {_PLACE[p['pred']]} the {t}"
    e = (_ent(facts, p["args"][0]) or {}).get("phrase")
    if ph in ("retreat", "letgo"):
        return f"move away from the {e}"
    return {"open": f"open the {e}", "close": f"close the {e}", "turnon": f"turn on the {e}",
            "turnoff": f"turn off the {e}"}[p["pred"]]
