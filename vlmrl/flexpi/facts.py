"""Exact simulator facts about a LIBERO scene, for mid-training labels (``docs/training/midtraining.md``): where the
task's goal entities are (world, the VLM's move frame, the agentview image), what the gripper touches or holds, which
goal predicates hold. Generic: every entity comes from the task's BDDL goal (``on`` / ``in`` / ``open`` / ``close`` /
``turnon`` / ``turnoff``), nothing is per task. Runs in Flex-π's environment (LIBERO, robosuite); the server attaches
them to observations of slots reset with ``"facts": true`` (``vlmrl.flexpi.server``). The VLM never sees them: the
mid-training data builders (``vlmrl.midtrain``) turn them into reasoning and perception targets.

``scene_facts`` returns plain JSON-able values::

    {"hand": [x, y, z] cm (world), "hand_px": [u, v] (agentview, upright, in [0, 1], u right, v down),
     "fingers": the finger opening (cm), "held": the goal entity both finger pads touch (or None),
     "entities": [{"key": BDDL name, "name": words, "kind": object | fixture | region,
                   "pos": cm (world), "offset": cm (move frame, from the hand), "px": [u, v] | None,
                   "box": [u0, v0, u1, v1] | None, "contact": bool, "grasped": bool, "lift": cm above its start}],
     "predicates": [{"pred": "on", "args": [BDDL names], "ok": bool}], "success": bool}
"""
from __future__ import annotations

import re

import numpy as np

# the VLM's move frame -> LIBERO's world frame (as vlmrl.flexpi.server)
VLM_TO_WORLD = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
_PARTS = ("top", "middle", "bottom")


def readable(name: str) -> str:
    """A BDDL entity name as words, as the protocol's object lines name it: ``akita_black_bowl_1`` -> ``akita black
    bowl``, ``basket_1_contain_region`` -> ``basket`` (``vlmrl.flexpi.server.readable``)."""
    name = re.sub(r"_\d+(_.*)?$", "", name)
    return name.replace("_", " ")


def describe(name: str) -> str:
    """A BDDL entity name as a noun phrase that keeps a region's part: ``wooden_cabinet_1_top_region`` -> ``top
    drawer of the wooden cabinet``, ``microwave_1`` -> ``microwave``, ``flat_stove_1_cook_region`` -> ``flat stove``.
    Generic string rules only (drawers are a cabinet's top / middle / bottom regions)."""
    m = re.match(r"^(.*?)_\d+_(.*)_region$", name)
    if m:
        base, part = m.group(1).replace("_", " "), m.group(2)
        if part in _PARTS and "cabinet" in base:
            return f"{part} drawer of the {base}"
        return base
    return readable(name)


def goal_predicates(env) -> list[list[str]]:
    """The BDDL goal as ``[[pred, arg, ...], ...]`` (lower-case predicate names)."""
    return [[str(g[0]).lower(), *map(str, g[1:])] for g in env.env.parsed_problem["goal_state"]]


def goal_entity_names(env) -> list[str]:
    """Every argument of the goal's predicates, in order, without repeats."""
    out = []
    for g in goal_predicates(env):
        for a in g[1:]:
            if a not in out:
                out.append(a)
    return out


def entity_kind(env, name: str) -> str:
    e = env.env
    if name in e.objects_dict:
        return "object"
    if name in e.fixtures_dict:
        return "fixture"
    return "region"


def entity_model(env, name: str):
    """The robosuite model an entity belongs to (a region: its parent object or fixture), or None."""
    e = env.env
    if name in e.objects_dict:
        return e.objects_dict[name]
    if name in e.fixtures_dict:
        return e.fixtures_dict[name]
    site = getattr(e, "object_sites_dict", {}).get(name)
    parent = getattr(site, "parent_name", None)
    return entity_model(env, parent) if parent and parent != name else None


def entity_root(env, name: str) -> str | None:
    """The object / fixture name whose body an entity is (itself, or a region's parent)."""
    e = env.env
    if name in e.objects_dict or name in e.fixtures_dict:
        return name
    site = getattr(e, "object_sites_dict", {}).get(name)
    parent = getattr(site, "parent_name", None)
    return entity_root(env, parent) if parent and parent != name else None


def entity_pos(env, name: str) -> np.ndarray:
    return np.array(env.env.object_states_dict[name].get_geom_state()["pos"], np.float64)


def project_agentview(env, points_world) -> np.ndarray:
    """World points (N, 3, m) -> (N, 2) (u, v) in [0, 1] of the upright agentview frame (u right, v down)."""
    sim = env.env.sim
    cid = sim.model.camera_name2id("agentview")
    pos, rot = np.asarray(sim.data.cam_xpos[cid]), np.asarray(sim.data.cam_xmat[cid]).reshape(3, 3)
    f = 0.5 / np.tan(np.deg2rad(float(sim.model.cam_fovy[cid])) / 2)
    c = (np.asarray(points_world, np.float64).reshape(-1, 3) - pos) @ rot
    z = np.maximum(-c[:, 2], 1e-6)
    return np.stack([0.5 + f * c[:, 0] / z, 0.5 - f * c[:, 1] / z], 1)


def _subtree_geoms(model, root_body: int) -> np.ndarray:
    """Geoms of a body and its descendants; the visual ones (robosuite's group 1) when there are any."""
    parent = np.asarray(model.body_parentid)
    inside = np.zeros(len(parent), bool)
    inside[root_body] = True
    for b in range(len(parent)):                  # MuJoCo orders bodies parent-first
        if b != root_body and inside[parent[b]]:
            inside[b] = True
    geoms = np.nonzero(inside[np.asarray(model.geom_bodyid)])[0]
    vis = geoms[np.asarray(model.geom_group)[geoms] == 1]
    return vis if len(vis) else geoms


def world_corners(env, name: str) -> np.ndarray | None:
    """The 8 corners of each geom's bounding box of an object / fixture (world, m), stacked; None for a region."""
    e = env.env
    root = entity_root(env, name)
    if root is None or root != name or root not in getattr(e, "obj_body_id", {}):
        return None
    m, d = e.sim.model, e.sim.data
    aabb = getattr(m, "geom_aabb", None)
    if aabb is None:
        aabb = m._model.geom_aabb
    aabb = np.asarray(aabb).reshape(-1, 6)
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], np.float64)
    out = []
    for g in _subtree_geoms(m, e.obj_body_id[root]):
        c, h = aabb[g, :3], aabb[g, 3:]
        local = c + signs * h
        out.append(np.asarray(d.geom_xpos[g]) + local @ np.asarray(d.geom_xmat[g]).reshape(3, 3).T)
    return np.concatenate(out) if out else None


def image_box(env, name: str) -> list[float] | None:
    """An entity's box in the agentview image ``[u0, v0, u1, v1]`` (in [0, 1], clipped), from its geoms' projected
    bounding boxes; None for a region or an entity outside the frame."""
    pts = world_corners(env, name)
    if pts is None:
        return None
    uv = project_agentview(env, pts)
    lo, hi = np.clip(uv.min(0), 0, 1), np.clip(uv.max(0), 0, 1)
    if (hi - lo).min() <= 1e-3:
        return None
    return [float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])]


def _finger_geoms(gripper) -> list[str]:
    g = gripper.important_geoms
    return list(g["left_finger"]) + list(g["right_finger"])


def eval_predicate(env, pred: list[str]) -> bool:
    try:
        return bool(env.env._eval_predicate(pred))
    except Exception:                                    # an unknown predicate: unknown, so not satisfied
        return False


def initial_heights(env) -> dict[str, float]:
    """Each goal entity's height (cm) now, the reference for ``lift``."""
    return {n: float(entity_pos(env, n)[2] * 100.0) for n in goal_entity_names(env)}


def scene_facts(env, obs, z0: dict[str, float] | None = None) -> dict:
    """The facts above for ``env`` at observation ``obs``; ``z0``: ``initial_heights`` at the episode's start."""
    e = env.env
    gripper = e.robots[0].gripper
    hand = np.asarray(obs["robot0_eef_pos"], np.float64)
    fingers = _finger_geoms(gripper)
    ents, held = [], None
    for name in goal_entity_names(env):
        pos = entity_pos(env, name)
        model = entity_model(env, name)
        kind = entity_kind(env, name)
        contact = grasped = False
        if model is not None:
            try:
                contact = bool(e.check_contact(fingers, model))
                grasped = kind == "object" and bool(e._check_grasp(gripper, model))
            except Exception:
                pass
        if grasped and held is None:
            held = name
        box = image_box(env, name) if kind != "region" else None
        px = ([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2] if box is not None else
              project_agentview(env, pos[None])[0].tolist())
        if not (0 <= px[0] <= 1 and 0 <= px[1] <= 1):
            px = None
        ents.append({"key": name, "name": readable(name), "phrase": describe(name), "kind": kind,
                     "pos": (pos * 100.0).tolist(), "offset": (VLM_TO_WORLD.T @ (pos - hand) * 100.0).tolist(),
                     "px": [float(x) for x in px] if px is not None else None, "box": box,
                     "contact": contact, "grasped": grasped,
                     "lift": float(pos[2] * 100.0 - (z0 or {}).get(name, pos[2] * 100.0))})
    preds = [{"pred": p[0], "args": p[1:], "ok": eval_predicate(env, p)} for p in goal_predicates(env)]
    q = np.asarray(obs["robot0_gripper_qpos"], np.float64)
    return {"hand": (hand * 100.0).tolist(), "hand_px": project_agentview(env, hand[None])[0].tolist(),
            "fingers": float(np.abs(q[:2]).sum() * 100.0), "held": held, "entities": ents, "predicates": preds,
            "success": bool(all(p["ok"] for p in preds)) if preds else False}


def goal_entity_positions(env) -> list[tuple[str, np.ndarray]]:
    """``(name, position m)`` of every goal entity (pick-and-place objects and targets, and the entities of the
    other predicates: a drawer's region, the stove), for the VLM's object lines when every goal is listed."""
    return [(n, entity_pos(env, n)) for n in goal_entity_names(env)]
