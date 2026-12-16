"""The VLM's steering commands for a low-level policy, and how each becomes a hand target (pure numpy).

A command is a hand target in one of several forms, plus the gripper:

* ``delta``: a displacement ``(dx, dy, dz)`` in cm in the camera-aligned move frame of ``vlmrl.envs.libero`` (+dx right
  in the image, +dy away from the camera, +dz up);
* ``point``: a point ``(x, y)`` in the agentview image (upright, as the VLM sees it), in Qwen-style coordinates
  normalized to [0, 1000] over the width and height, optionally with ``dz`` cm above the surface seen there;
* ``box``: a box ``(x0, y0, x1, y1)`` in the same coordinates: the surface seen in its central part.

The grip is ``"open"`` / ``"close"`` (or a number: < 0 close, > 0 open, 0 keep). ``resolve`` turns any command into a
world-frame hand target given the hand's position and a ``pixel_to_world`` lookup (the 3D point seen at an image
pixel: from the simulator's depth when executing, from a world model's imagined pointmap when imagining), so every
low-level controller (``trust`` steering, imagine-then-act) takes the same targets. Other forms (e.g. a discrete code
looked up in a table of moves) need only another branch in ``parse`` and ``resolve``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from vlmrl.flexpi.server import VLM_TO_WORLD

KINDS = ("delta", "point", "box")


@dataclass
class Command:
    kind: str
    values: np.ndarray
    grip: float = 0.0                  # < 0 close, > 0 open, 0 keep (the env's convention)
    dz: float = 0.0                    # cm above the surface (point / box)
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        assert self.kind in KINDS, self.kind
        self.values = np.asarray(self.values, np.float64).reshape(-1)
        assert len(self.values) == {"delta": 3, "point": 2, "box": 4}[self.kind], (self.kind, self.values)


def _grip(g) -> float:
    if isinstance(g, str):
        g = g.strip().lower()
        return -1.0 if g.startswith(("close", "clos", "grasp", "grip")) else 1.0 if g.startswith(("open", "release")) else 0.0
    return float(np.sign(float(g))) if g is not None else 0.0


def parse(d: dict, max_delta: float = 15.0) -> Command:
    """A command from the VLM's JSON: ``{"dx", "dy", "dz", "grip"}``, ``{"point": [x, y], "dz"?, "grip"}`` or
    ``{"box": [x0, y0, x1, y1], "dz"?, "grip"}``. Raises ``ValueError`` on anything else."""
    if not isinstance(d, dict):
        raise ValueError("not an object")
    grip = _grip(d.get("grip", 0.0))
    if "point" in d or "box" in d:
        kind = "point" if "point" in d else "box"
        v = np.asarray(d[kind], np.float64).reshape(-1)
        if len(v) != (2 if kind == "point" else 4) or not np.all(np.isfinite(v)):
            raise ValueError(f"bad {kind}")
        dz = float(np.clip(float(d.get("dz", 0.0)), -max_delta, max_delta))
        return Command(kind, np.clip(v, 0.0, 1000.0), grip, dz)
    if all(k in d for k in ("dx", "dy", "dz")):
        v = np.array([float(d["dx"]), float(d["dy"]), float(d["dz"])])
        if not np.all(np.isfinite(v)):
            raise ValueError("bad delta")
        return Command("delta", np.clip(v, -max_delta, max_delta), grip)
    raise ValueError("no dx/dy/dz, point or box")


def to_pixels(norm_xy: np.ndarray, width: int, height: int) -> np.ndarray:
    """[0, 1000]-normalized image coordinates -> pixel coordinates (x right, y down, pixel centres)."""
    xy = np.asarray(norm_xy, np.float64).reshape(-1, 2) / 1000.0
    return np.stack([np.clip(xy[:, 0] * width, 0, width - 1), np.clip(xy[:, 1] * height, 0, height - 1)], 1)


def box_samples(box: np.ndarray, k: int = 5, inner: float = 0.5) -> np.ndarray:
    """A ``k`` x ``k`` grid of normalized points over the central ``inner`` share of a box."""
    x0, y0, x1, y1 = np.asarray(box, np.float64)
    cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, abs(x1 - x0) * inner / 2, abs(y1 - y0) * inner / 2
    g = np.linspace(-1.0, 1.0, k)
    return np.array([[cx + a * hw, cy + b * hh] for b in g for a in g])


def resolve(cmd: Command, hand: np.ndarray, pixel_to_world: Callable[[np.ndarray], np.ndarray] | None = None,
            max_delta: float = 15.0) -> np.ndarray:
    """The world-frame hand target (m) of a command. ``pixel_to_world``: [k, 2] normalized image points -> [k, 3]
    world points seen there (NaN where nothing is); needed for ``point`` and ``box``. A box's target is the median of
    the points seen in its central part. Image targets are clipped to ``max_delta`` cm from the hand, as moves are."""
    hand = np.asarray(hand, np.float64)
    if cmd.kind == "delta":
        return hand + VLM_TO_WORLD @ (cmd.values / 100.0)
    assert pixel_to_world is not None, f"a {cmd.kind} command needs pixel_to_world"
    pts = cmd.values[None] if cmd.kind == "point" else box_samples(cmd.values)
    w = np.asarray(pixel_to_world(pts), np.float64).reshape(-1, 3)
    w = w[np.all(np.isfinite(w), 1)]
    if not len(w):
        return hand.copy()
    target = np.median(w, 0) + np.array([0.0, 0.0, cmd.dz / 100.0])
    d = target - hand
    n = np.linalg.norm(d)
    return hand + d * min(1.0, (max_delta / 100.0) / max(n, 1e-9))


def backproject(pix: np.ndarray, depth: np.ndarray, K: np.ndarray, cam_to_world: np.ndarray) -> np.ndarray:
    """World points [k, 3] seen at pixels ``pix`` [k, 2] (x right, y down) of a pinhole camera (OpenCV axes: x right,
    y down, z forward) with intrinsics ``K`` and pose ``cam_to_world`` [4, 4], from its metric depth image [H, W]
    (z along the optical axis). NaN where the depth is not finite or non-positive."""
    pix = np.asarray(pix, np.float64).reshape(-1, 2)
    H, W = depth.shape
    c = np.clip(np.round(pix).astype(int), 0, [W - 1, H - 1])
    z = depth[c[:, 1], c[:, 0]].astype(np.float64)
    x = (pix[:, 0] - K[0, 2]) / K[0, 0] * z
    y = (pix[:, 1] - K[1, 2]) / K[1, 1] * z
    p = cam_to_world @ np.stack([x, y, z, np.ones_like(z)])
    out = p[:3].T
    out[~(np.isfinite(z) & (z > 0))] = np.nan
    return out


def project(points: np.ndarray, K: np.ndarray, cam_to_world: np.ndarray) -> np.ndarray:
    """Pixels [k, 2] (x right, y down) of world points [k, 3]: the inverse of ``backproject``."""
    p = np.linalg.inv(cam_to_world) @ np.r_[np.asarray(points, np.float64).reshape(-1, 3).T, np.ones((1, len(points)))]
    return np.stack([K[0, 0] * p[0] / p[2] + K[0, 2], K[1, 1] * p[1] / p[2] + K[1, 2]], 1)
