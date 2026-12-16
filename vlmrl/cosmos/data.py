"""Counterfactual branch groups (``scripts/cosmos_branches.py``): one ``.npz`` per simulator state, K branches each.

=====================  ======================  =============================================================
key                    shape / dtype           content
=====================  ======================  =============================================================
pos, quat              (K, N+1, 3 / 4) f32     hand position (m, world) and orientation (x, y, z, w) before
                                               each native step and after the last
fingers                (K, N+1, 2) f32         finger joints (m)
objects                (K, N+1, M, 3) f32      every scene object's position (m; NaN if unreadable)
actions, grip          (K, N, 7) / (K, N) f32  executed native actions; their gripper command (-1 open, +1 close)
success                (K,) bool               LIBERO's success during the branch
img_<slot>             (K * F,) bytes          JPEG renders every ``frame_every`` steps (F of them), row-major
px_<slot>              (K, F, 1+M, 2) f32      the hand, then each object, projected into that render ((u, v) in
                                               [0, 1], u right, v down)
robot                  (K, N+1, B, 3) f32      points on the robot (``ROBOT_BODIES``: the hand body, the fingers)
robot_px_<slot>        (K, F, B, 2) f32        their projections
slot_keys / _cams      (S,) str                ``<camera>_<w>x<h>`` and the camera of each render
slot_sizes             (S, 2) i32              (w, h)
obj_names, goal        (M,) / (2,) str         objects; the BDDL goal's first (object, target)
kinds, targets, grips  (K,) str / (K, 3) / (K,) the move of each branch (target m, world; final grip)
frame_every            ()                      native steps between renders
meta_<key>             ()                      split, suite, task_id, instruction, demo, t, ...
=====================  ======================  =============================================================
"""
from __future__ import annotations

import io
import os
from dataclasses import dataclass, field

import numpy as np


def encode_jpeg(img: np.ndarray, quality: int = 95) -> bytes:
    from PIL import Image
    f = io.BytesIO()
    Image.fromarray(np.asarray(img, np.uint8)).save(f, format="JPEG", quality=quality)
    return f.getvalue()


def decode_jpeg(b: bytes) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(bytes(b))).convert("RGB"))


def save_group(path: str, branches, *, names, goal, kinds, targets, grips, slots: dict, frame_every: int,
               meta: dict) -> str:
    """``branches``: recorders with ``pos, quat, fingers, objects`` (N+1 rows), ``actions, grip`` (N rows),
    ``frames[slot]`` (JPEG bytes) and ``px[slot]`` (F rows each), ``success``."""
    st = lambda attr: np.stack([np.stack(getattr(b, attr)) for b in branches]).astype(np.float32)
    out = {k: st(k) for k in ("pos", "quat", "fingers", "objects", "actions", "grip")}
    out["success"] = np.array([bool(b.success) for b in branches])
    if getattr(branches[0], "robot", None):
        out["robot"] = st("robot")
    for key in slots:
        out[f"img_{key}"] = np.array([f for b in branches for f in b.frames[key]], dtype=bytes)
        out[f"px_{key}"] = np.stack([np.stack(b.px[key]) for b in branches]).astype(np.float32)
        if getattr(branches[0], "robot_px", None) and branches[0].robot_px.get(key):
            out[f"robot_px_{key}"] = np.stack([np.stack(b.robot_px[key]) for b in branches]).astype(np.float32)
    out["slot_keys"] = np.array(list(slots))
    out["slot_cams"] = np.array([v[0] for v in slots.values()])
    out["slot_sizes"] = np.array([(v[1], v[2]) for v in slots.values()], np.int32)
    out["obj_names"] = np.array(list(names))
    out["goal"] = np.array(list(goal))
    out["kinds"] = np.array(list(kinds))
    out["targets"] = np.asarray(targets, np.float32)
    out["grips"] = np.asarray(grips, np.float32)
    out["frame_every"] = np.int32(frame_every)
    for k, v in meta.items():
        out[f"meta_{k}"] = np.asarray(v)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **out)
    os.replace(tmp, path)
    return path


@dataclass
class Group:
    path: str
    arrays: dict
    meta: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: str) -> "Group":
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        meta = {k[5:]: arrays[k].item() for k in arrays if k.startswith("meta_")}
        return cls(path, arrays, meta)

    def __getitem__(self, k):
        return self.arrays[k]

    @property
    def K(self) -> int:
        return len(self.arrays["kinds"])

    @property
    def steps(self) -> int:
        return self.arrays["actions"].shape[1]

    @property
    def frame_steps(self) -> np.ndarray:
        F = self.arrays["px_" + str(self.arrays["slot_keys"][0])].shape[1]
        return np.arange(F) * int(self.arrays["frame_every"])

    def slot_key(self, camera: str, w: int, h: int) -> str:
        return f"{camera}_{w}x{h}"

    def frames(self, key: str) -> np.ndarray:
        """(K, F, h, w, 3) uint8 renders of slot ``key``."""
        blobs = self.arrays[f"img_{key}"]
        F = len(blobs) // self.K
        return np.stack([decode_jpeg(b) for b in blobs]).reshape(self.K, F, *decode_jpeg(blobs[0]).shape)

    def displacement(self) -> np.ndarray:
        """(K, M) how far each object moved over each branch (m; max over the branch of the distance from its start)."""
        o = self.arrays["objects"].astype(np.float64)
        return np.nanmax(np.linalg.norm(o - o[:, :1], axis=-1), axis=1)

    def contact(self, thresh: float = 0.01) -> np.ndarray:
        """(K,) the branch moved some object by more than ``thresh`` m."""
        d = np.nan_to_num(self.displacement(), nan=0.0)
        return (d > thresh).any(-1)

    def moved_object(self) -> np.ndarray:
        """(K,) the index of the object that moved most in each branch."""
        return np.argmax(np.nan_to_num(self.displacement(), nan=-1.0), axis=-1)
