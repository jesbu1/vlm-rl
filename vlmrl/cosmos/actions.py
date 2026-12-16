"""LIBERO hand trajectories as Cosmos3 action rows.

Cosmos3-Edge has one action projection per embodiment domain; the released checkpoint's LIBERO domain (id 5) was
never trained (its projection is at initialization, zero bias), so LIBERO is driven through the trained Franka
domain that DROID uses (``droid_lerobot``, id 8, shared with RoboMIND-Franka). Its rows, as cosmos-framework's
``DROIDLeRobotDataset`` builds them (``action_space="midtrain"``, ``pose_convention="backward_framewise"``):

* the end-effector pose of every frame (15 fps), post-rotated into the shared OpenCV-style frame
  (``R @ TO_OPENCV``), then per-frame deltas ``T_i^-1 @ T_{i+1}``: translation (m, in the previous frame's axes) and the
  first two columns of the rotation (rot6d), 9 values;
* the gripper (1 = open, 0 = closed);
* quantile-normalized with DROID's bundled q01 / q99 (``2 (x - q01) / (q99 - q01) - 1``), clamped to [-1, 1]
  (``apply_forward_clamp``).

DROID's poses are of ``panda_link8``; LIBERO's ``robot0_eef_quat`` is robosuite's ``right_hand`` body, which is
``panda_hand``: ``panda_link8`` turned -45 degrees about its z axis, so ``frame="link8"`` turns it back
(``frame="hand"`` keeps it; that is also LIBERO's wrist camera's OpenCV frame). Neither is how the model reads
LIBERO's motion; ``frame="fit"`` is (``FRAMES``). Numpy only.
"""
from __future__ import annotations

import numpy as np

# cosmos-framework: cosmos_framework/data/generator/action/normalizer_stats/droid_lerobot_stats.json
DROID_Q01 = np.array([-0.014200, -0.013416, -0.015206, 0.998459, -0.047659, -0.034774, -0.047609, 0.998428,
                      -0.035553, 0.0])
DROID_Q99 = np.array([0.014515, 0.011517, 0.014520, 1.0, 0.047596, 0.034660, 0.047654, 1.0, 0.038888, 1.0])
TO_OPENCV = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])       # cosmos-framework _DROID_TO_OPENCV
LIBERO_HZ = 20.0                     # LIBERO's control rate (one native step = 1 / 20 s)
DROID_FPS = 15.0                     # the DROID domain's frame rate
CHUNK = 16                           # actions per Cosmos chunk (chunk + 1 frames)


def rot_z(deg: float) -> np.ndarray:
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _orthonormal(M) -> np.ndarray:
    U, _, Vt = np.linalg.svd(np.asarray(M, np.float64))
    return U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt


# local-frame post-rotations from robosuite's right_hand to the action frame. ``hand``: the wrist camera's OpenCV
# frame (x right, y down, z forward; what cosmos-framework's own LIBERO loader uses); ``link8``: DROID's flange
# convention; ``fit``: the frame Cosmos3-Edge's inverse dynamics reads LIBERO's hand motion in (scripts/cosmos_idcal.py
# on 14 training-task groups, 1,475 moving frame pairs: R^2 0.71, read at FIT_SCALE x the true speed): the wrist
# camera's frame turned 180 degrees about its optical axis and tilted about 20 degrees. Forward dynamics follows LIBERO
# best in it at the true scale (``scale=1``; 0.63 and 1.4 were worse), so FIT_SCALE is a reading, not a setting.
FIT_SCALE = 0.63
FRAMES = {"link8": rot_z(45.0) @ TO_OPENCV, "hand": TO_OPENCV,
          "fit": _orthonormal([[-0.036, 0.941, 0.337], [-0.999, -0.025, -0.036], [-0.025, -0.338, 0.941]])}


def quat_xyzw_to_mat(q: np.ndarray) -> np.ndarray:
    """(..., 4) quaternions (x, y, z, w; robosuite's order) -> (..., 3, 3) rotation matrices."""
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def _nlerp(q0: np.ndarray, q1: np.ndarray, w: np.ndarray) -> np.ndarray:
    q1 = np.where((np.sum(q0 * q1, -1, keepdims=True) < 0), -q1, q1)
    q = (1 - w)[:, None] * q0 + w[:, None] * q1
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def frame_steps(n_frames: int, fps: float = DROID_FPS, hz: float = LIBERO_HZ) -> np.ndarray:
    """The (fractional) native step of each of ``n_frames`` frames at ``fps``."""
    return np.arange(n_frames) * hz / fps


def resample(pos: np.ndarray, quat: np.ndarray, steps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-native-step hand positions (T, 3) and quaternions (T, 4, xyzw) at fractional ``steps``: positions
    linearly, orientations by normalized lerp (steps are 1 / 20 s apart). Steps past the end hold the last pose."""
    pos, quat = np.asarray(pos, np.float64), np.asarray(quat, np.float64)
    s = np.clip(np.asarray(steps, np.float64), 0, len(pos) - 1)
    i0 = np.minimum(np.floor(s).astype(int), len(pos) - 1)
    i1 = np.minimum(i0 + 1, len(pos) - 1)
    w = s - i0
    p = (1 - w)[:, None] * pos[i0] + w[:, None] * pos[i1]
    return p, quat_xyzw_to_mat(_nlerp(quat[i0], quat[i1], w))


def framewise_deltas(pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """Absolute poses (N, 3) / (N, 3, 3) -> (N - 1, 9) ``[t, rot6d]`` of ``T_i^-1 @ T_{i+1}`` (rot6d: the first two
    columns of the relative rotation, column-major, as cosmos-framework's ``convert_rotation(..., "rot6d")``)."""
    Ri = rot[:-1]
    t = np.einsum("nji,nj->ni", Ri, pos[1:] - pos[:-1])                  # R_i^T (p_{i+1} - p_i)
    Rd = np.einsum("nji,njk->nik", Ri, rot[1:])                           # R_i^T R_{i+1}
    return np.concatenate([t, Rd[:, :, 0], Rd[:, :, 1]], -1)


def normalize(x: np.ndarray, q01: np.ndarray = DROID_Q01, q99: np.ndarray = DROID_Q99,
              clamp: bool = True) -> np.ndarray:
    y = 2.0 * (np.asarray(x, np.float64) - q01) / np.maximum(q99 - q01, 1e-8) - 1.0
    return np.clip(y, -1.0, 1.0) if clamp else y


def denormalize(y: np.ndarray, q01: np.ndarray = DROID_Q01, q99: np.ndarray = DROID_Q99) -> np.ndarray:
    return 0.5 * (np.asarray(y, np.float64) + 1.0) * (q99 - q01) + q01


def grip_value(cmd: np.ndarray, open_is: float = 1.0) -> np.ndarray:
    """LIBERO's gripper command (-1 open, +1 close) -> the domain's gripper (``open_is`` for open, the other end of
    [0, 1] for closed)."""
    closed = np.asarray(cmd, np.float64) > 0
    return np.where(closed, 1.0 - open_is, open_is)


def droid_rows(pos: np.ndarray, quat: np.ndarray, grip_cmd: np.ndarray, n_actions: int, fps: float = DROID_FPS,
               frame="hand", open_is: float = 1.0, clamp: bool = True, scale: float = 1.0) -> np.ndarray:
    """A LIBERO trace -> ``n_actions`` normalized 10-D action rows of the DROID domain at ``fps``.

    ``pos`` (T + 1, 3, m) and ``quat`` (T + 1, 4, xyzw): the hand before each native step and after the last;
    ``grip_cmd`` (T,): the gripper command of each step. Row k is the transition from frame k to frame k + 1 (frame k
    at native step ``k * 20 / fps``); its gripper is the command of the step being executed at frame k.
    ``frame``: a ``FRAMES`` key or a 3x3 post-rotation; ``scale`` multiplies the translations (e.g. ``FIT_SCALE``)."""
    steps = frame_steps(n_actions + 1, fps)
    p, R = resample(pos, quat, steps)
    R = R @ (FRAMES[frame] if isinstance(frame, str) else np.asarray(frame, np.float64))
    pose = framewise_deltas(p, R)
    pose[:, :3] *= scale
    g = np.asarray(grip_cmd, np.float64)
    gi = np.minimum(np.floor(steps[:-1] + 1e-6).astype(int), len(g) - 1)
    rows = np.concatenate([pose, grip_value(g[gi], open_is)[:, None]], -1)
    return normalize(rows, clamp=clamp).astype(np.float32)


def fit_frame(pred: np.ndarray, true: np.ndarray) -> tuple[np.ndarray, float, float]:
    """The rotation M and scale s with ``pred ~ s * true @ M`` (row vectors; Kabsch), and the fit's R^2. ``true``:
    translations in some frame (e.g. the hand's), ``pred``: the same motions as a model reads them (in its action
    frame), so that the model's frame is ``R_frame @ M``."""
    pred, true = np.asarray(pred, np.float64), np.asarray(true, np.float64)
    U, S, Vt = np.linalg.svd(true.T @ pred)
    d = np.sign(np.linalg.det(U @ Vt))
    M = U @ np.diag([1.0, 1.0, d]) @ Vt
    s = float((S * [1.0, 1.0, d]).sum() / max((true ** 2).sum(), 1e-12))
    res = pred - s * true @ M
    r2 = 1.0 - float((res ** 2).sum() / max(((pred - pred.mean(0)) ** 2).sum(), 1e-12))
    return M, s, r2


def chunks(rows: np.ndarray, chunk: int = CHUNK) -> list[np.ndarray]:
    """Split action rows into whole chunks (a short tail is dropped)."""
    return [rows[i:i + chunk] for i in range(0, len(rows) - chunk + 1, chunk)]
