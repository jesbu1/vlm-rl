"""Visual domains for LIBERO: the same simulator and dynamics, rendered differently (Stage 2 of docs/research_plan.md:
a target domain R known only through its data, standing in for the real world; S is standard LIBERO).

A domain is ONE fixed, generic visual shift applied to the compiled MuJoCo model (no per-task code, no new assets):

* the agentview camera moved by ``cam_offset`` (m, world) and turned by ``cam_yaw`` (about the world's vertical) and
  ``cam_pitch`` (about its own horizontal axis), degrees;
* the lights recoloured (``light_diffuse``), redirected (``light_dir``), with ``light_specular`` and a headlight
  ambient term;
* the scene's own surfaces (every material not on the robot or on a task object or fixture: table, floor, walls,
  backgrounds) tinted (``tints``: material-name substring -> RGB multiplier of its texture, first match wins) and their
  textures repeated ``texrepeat`` times more densely.

``R`` is chosen outside LIBERO-PLUS's perturbation sets, so that LIBERO-PLUS stays a zero-shot test: its camera
variants orbit the scene's pivot by whole degrees and scale the distance, ours translates the camera and turns it in
place by fractional degrees; its lights are white, grey or pure red / green / blue with specular 0 / 0.3 / 0.7,
ours are amber with specular 0.15 from a tilted direction; its tables and backgrounds swap in other texture images
(bricks, tiles, canvases, ...) at texrepeat 1, ours keep LIBERO's own textures, tinted, at texrepeat 2.

``apply_domain(env, "R")`` edits an env in place and re-applies after every ``reset`` (a hard reset recompiles the
model). Physics is untouched: replaying the same actions gives the same states in S and R.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class VisualDomain:
    name: str
    cam_offset: tuple = (0.0, 0.0, 0.0)
    cam_yaw: float = 0.0
    cam_pitch: float = 0.0
    light_diffuse: tuple | None = None
    light_dir: tuple | None = None
    light_specular: float | None = None
    headlight_ambient: float | None = None
    tints: tuple = ()                          # ((substring, (r, g, b)), ...); "" matches every scene material
    texrepeat: float = 1.0


DOMAINS: dict[str, VisualDomain | None] = {
    "S": None,
    "R": VisualDomain(
        name="R",
        cam_offset=(-0.04, 0.035, 0.025),       # 4 cm toward the robot, 3.5 cm to the side, 2.5 cm up
        cam_yaw=3.5, cam_pitch=-2.5,
        light_diffuse=(0.95, 0.74, 0.52), light_dir=(0.35, 0.25, -0.9), light_specular=0.15, headlight_ambient=0.22,
        tints=(("floor", (0.55, 0.52, 0.62)), ("wall", (1.0, 0.86, 0.66)), ("table", (0.52, 0.80, 0.76)),
               ("", (0.92, 0.84, 0.74))),
        texrepeat=2.0),
}


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _axis_quat(axis, deg):
    a = np.deg2rad(deg) / 2
    return np.r_[np.cos(a), np.sin(a) * np.asarray(axis, float)]


def scene_materials(env) -> list[tuple[int, str]]:
    """(id, name) of the materials of the scene itself: not on the robot, its gripper or mount, nor on any of the
    task's objects or fixtures (their bodies are named after them)."""
    import mujoco
    m = env.env.sim.model._model
    inner = env.env
    own = [str(n) for n in list(getattr(inner, "objects_dict", {})) + list(getattr(inner, "fixtures_dict", {}))]
    out = {}
    for g in range(m.ngeom):
        mid = int(m.geom_matid[g])
        if mid < 0:
            continue
        body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
        if body.startswith(("robot", "gripper", "mount")) or any(body.startswith(o) for o in own):
            continue
        out[mid] = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MATERIAL, mid) or ""
    return sorted(out.items())


def _apply(env, d: VisualDomain):
    import mujoco
    m = env.env.sim.model._model
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "agentview")
    if cid >= 0:
        q = _quat_mul(_axis_quat((0, 0, 1), d.cam_yaw), np.array(m.cam_quat[cid]))    # yaw about the world vertical
        q = _quat_mul(q, _axis_quat((1, 0, 0), d.cam_pitch))                         # pitch about its own x
        m.cam_pos[cid] = np.array(m.cam_pos[cid]) + np.asarray(d.cam_offset)
        m.cam_quat[cid] = q / np.linalg.norm(q)
    for i in range(m.nlight):
        if d.light_diffuse is not None:
            m.light_diffuse[i] = d.light_diffuse
        if d.light_dir is not None:
            v = np.asarray(d.light_dir, float)
            m.light_dir[i] = v / np.linalg.norm(v)
        if d.light_specular is not None:
            m.light_specular[i] = d.light_specular
    if d.headlight_ambient is not None:
        m.vis.headlight.ambient[:] = d.headlight_ambient
    for mid, name in scene_materials(env):
        for key, rgb in d.tints:
            if key in name.lower():
                m.mat_rgba[mid, :3] = np.asarray(m.mat_rgba[mid, :3]) * np.asarray(rgb)
                break
        m.mat_texrepeat[mid] = np.asarray(m.mat_texrepeat[mid]) * d.texrepeat
    env.env.sim.forward()
    env._domain_model = id(m)


def apply_domain(env, name):
    """Render ``env`` in the visual domain ``name`` (a ``DOMAINS`` key or a ``VisualDomain``; S / None: unchanged),
    now and after every reset that rebuilds the model."""
    d = name if isinstance(name, VisualDomain) else DOMAINS[name or "S"]
    if d is None or getattr(env, "_domain", None) == d.name:
        return env
    _apply(env, d)
    env._domain = d.name
    reset = env.reset

    def reset_in_domain(*a, **k):
        out = reset(*a, **k)
        if getattr(env, "_domain_model", None) != id(env.env.sim.model._model):     # a hard reset: a new model
            _apply(env, d)
            try:
                out = env.env._get_observations(force_update=True)
            except Exception:                                   # noqa: BLE001 - no observation refresh to call
                pass
        return out

    env.reset = reset_in_domain
    return env
