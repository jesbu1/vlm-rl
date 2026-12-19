"""Native-action LIBERO traces for the chunk WAM (``WAMConfig.chunk > 1``): the on-disk format and its writer.

A *trace* is a run of LIBERO's native 7-D OSC actions at 20 Hz (a human demonstration, a Flex-π-steered episode, a
perturbed branch, play). It is stored as *rows*, one observation every ``BLOCK`` native steps, each with the ``BLOCK``
actions executed from it, so a chunk of H actions spans H / BLOCK rows and its outcome is the row H / BLOCK later.
One ``.npz`` shard holds many traces (``vlmrl.wam.data.EpisodeData.load`` reads it: step arrays have one row per
observation, ``ep_`` arrays one row per trace).

=================  ======================  ===================================================================
key                shape / dtype           content
=================  ======================  ===================================================================
agentview, wrist   (N,) bytes              JPEG (quality 95) of the upright 128x128 agentview / wrist frames
                                           (rendered at 256, box-downsampled: ``render_cameras``)
eef                (N, 3) f32              hand position (cm, world frame)
eef_px             (N, 2) f32              the hand projected into the agentview: (u, v) in [0, 1] of the upright
                                           frame (u right, v down; ``project_agentview``)
rot                (N, 3) f32              hand orientation (axis-angle, rad)
fingers            (N, 2) f32              the gripper's finger joints (cm)
objects            (N, 2, 3) f32           the BDDL goal's first object and its target (cm, world; NaN if none)
actions            (N, BLOCK, 7) f32       the native actions executed from this row (NaN past the trace's end)
success            (N,) bool               LIBERO's success at this row
t                  (N,) i32                native step of this row within the trace
episode            (N,) i32                trace index within the shard
ep_env_name        (E,) str                ``suite:task_id``
ep_instruction     (E,) str                the task's instruction
ep_kind            (E,) str                demo | flexpi_<kind> | noised | random | straight | play
ep_policy_ok       (E,) i8                 1: the trace's actions are policy labels (demonstrations, Flex-π);
                                           0: world-model data only
ep_demo, ep_start  (E,) i64                the demonstration it starts from (-1: none) and that start's step
ep_noise           (E,) f32                the perturbation's scale (-1: none)
ep_env_seed        (E,) i64                the env's seed (it places the fixtures; -1: not recorded)
frame              (3, 3) f32              columns: the VLM's move axes in world coordinates (``VLM_TO_WORLD``)
=================  ======================  ===================================================================
"""
from __future__ import annotations

import io
import os
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

BLOCK = 4                     # native steps per row (20 Hz -> 5 Hz)
SIZE = 128                    # stored frame size (rendered at 2 * SIZE)
CAMERAS = ("agentview", "wrist")
NATIVE_STEP = {"eef": np.float32, "eef_px": np.float32, "rot": np.float32, "fingers": np.float32, "objects": np.float32,
               "actions": np.float32, "success": bool, "t": np.int32}
NATIVE_EP_STR = ("env_name", "instruction", "kind")
NATIVE_EP_NUM = {"policy_ok": np.int8, "demo": np.int64, "start": np.int64, "noise": np.float32, "env_seed": np.int64,
                 "move": np.int8, "move_end": np.int64, "finish_moves": np.int64}   # wam_move traces: the command's
                                                  # kind (libero_wam_probe.MOVES), where its execution ended (step t),
                                                  # the finisher's moves (-1: did not succeed)


def encode_jpeg(img: np.ndarray, quality: int = 95) -> bytes:
    from PIL import Image
    f = io.BytesIO()
    Image.fromarray(np.asarray(img, np.uint8)).save(f, format="JPEG", quality=quality)
    return f.getvalue()


def decode_jpeg(b: bytes) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(bytes(b))).convert("RGB"))


def decode_frames(blobs: np.ndarray) -> np.ndarray:
    """(N,) JPEG bytes -> (N, H, W, 3) uint8."""
    return np.stack([decode_jpeg(b) for b in blobs]) if len(blobs) else np.zeros((0, SIZE, SIZE, 3), np.uint8)


def downsample(img: np.ndarray, size: int = SIZE) -> np.ndarray:
    """Box-filter an (H, W, 3) frame whose side is a multiple of ``size`` down to ``size``."""
    k = img.shape[0] // size
    return img.reshape(size, k, size, k, 3).mean((1, 3)).round().astype(np.uint8)


@dataclass
class NativeTrace:
    """One trace being recorded: ``add_row`` per observation, ``add_actions`` (``BLOCK`` actions) between rows."""
    env_name: str
    instruction: str
    kind: str
    meta: dict = field(default_factory=dict)      # policy_ok, demo, start, noise
    rows: dict = field(default_factory=lambda: {k: [] for k in (*CAMERAS, *NATIVE_STEP)})

    def add_row(self, frames: Sequence[np.ndarray], eef_cm, eef_px, rot, fingers_cm, objects_cm, success: bool,
                t: int):
        r = self.rows
        for cam, im in zip(CAMERAS, frames):
            r[cam].append(encode_jpeg(im))
        r["eef"].append(np.asarray(eef_cm, np.float32))
        r["eef_px"].append(np.asarray(eef_px, np.float32))
        r["rot"].append(np.asarray(rot, np.float32))
        r["fingers"].append(np.asarray(fingers_cm, np.float32))
        r["objects"].append(np.asarray(objects_cm, np.float32).reshape(2, 3))
        r["success"].append(bool(success))
        r["t"].append(int(t))

    def add_actions(self, actions):
        a = np.full((BLOCK, 7), np.nan, np.float32)
        x = np.asarray(actions, np.float32).reshape(-1, 7)[:BLOCK]
        a[:len(x)] = x
        self.rows["actions"].append(a)

    def __len__(self):
        return len(self.rows["t"])


def save_native(path: str, traces: Sequence[NativeTrace], frame: np.ndarray | None = None) -> str:
    """Write traces as one shard (see the module docstring); every trace's last row gets NaN actions."""
    traces = [t for t in traces if len(t)]
    out: dict[str, np.ndarray] = {}
    for cam in CAMERAS:
        out[cam] = np.array([b for t in traces for b in t.rows[cam]], dtype=bytes)
    for k, dt in NATIVE_STEP.items():
        rows = []
        for t in traces:
            v = list(t.rows[k])
            if k == "actions":
                v = (v + [np.full((BLOCK, 7), np.nan, np.float32)] * len(t))[:len(t)]
            rows.append(np.stack([np.asarray(x) for x in v]).astype(dt))
        out[k] = np.concatenate(rows) if rows else np.zeros((0,), dt)
    out["episode"] = np.concatenate([np.full(len(t), i, np.int32) for i, t in enumerate(traces)]) if traces else \
        np.zeros(0, np.int32)
    out["ep_env_name"] = np.array([t.env_name for t in traces])
    out["ep_instruction"] = np.array([t.instruction for t in traces])
    out["ep_kind"] = np.array([t.kind for t in traces])
    for k, dt in NATIVE_EP_NUM.items():
        out[f"ep_{k}"] = np.array([t.meta.get(k, -1) for t in traces], dtype=dt)
    out["frame"] = np.asarray(frame if frame is not None else np.full((3, 3), np.nan), np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **out)
    os.replace(tmp, path)
    return path


# ----------------------------------------------------------------------------- simulator side (needs LIBERO)

def render_cameras(env, size: int = SIZE) -> list[np.ndarray]:
    """The agentview and wrist frames of an env built without camera observations (``use_camera_obs=False``), upright
    (OpenGL renders bottom-up), rendered at ``2 * size`` and box-downsampled to ``size``."""
    sim = env.env.sim
    return [downsample(np.asarray(sim.render(width=2 * size, height=2 * size, camera_name=c))[::-1], size)
            for c in ("agentview", "robot0_eye_in_hand")]


def proprio(obs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(hand cm, axis-angle, finger joints cm) from a LIBERO observation."""
    q = np.asarray(obs["robot0_eef_quat"], np.float64)          # x, y, z, w
    w = float(np.clip(q[3], -1.0, 1.0))
    s = np.sqrt(max(1.0 - w * w, 0.0))
    aa = np.zeros(3) if s < 1e-8 else q[:3] / s * 2.0 * np.arccos(w)
    return (np.asarray(obs["robot0_eef_pos"]) * 100.0, aa, np.asarray(obs["robot0_gripper_qpos"]) * 100.0)


def project_agentview(env, points_world) -> np.ndarray:
    """World points (N, 3, m) -> (N, 2) (u, v) in [0, 1] of the upright agentview frame (u right, v down), from the
    simulator's camera (pose and field of view: also right for LIBERO-PLUS's moved cameras)."""
    sim = env.env.sim
    cid = sim.model.camera_name2id("agentview")
    pos, rot = np.asarray(sim.data.cam_xpos[cid]), np.asarray(sim.data.cam_xmat[cid]).reshape(3, 3)
    f = 0.5 / np.tan(np.deg2rad(float(sim.model.cam_fovy[cid])) / 2)       # focal length in frame heights (square)
    c = (np.asarray(points_world, np.float64).reshape(-1, 3) - pos) @ rot    # camera frame: x right, y up, -z forward
    z = np.maximum(-c[:, 2], 1e-6)
    return np.stack([0.5 + f * c[:, 0] / z, 0.5 - f * c[:, 1] / z], 1).astype(np.float32)


def native_records(paths, tasks=None, max_records: int | None = None, seed: int = 0, kinds=("demo",)) -> list[dict]:
    """``dataset_loader`` for ``env=libero_wam`` with the native-chunk WAM (``vlmrl.wam.native_wam.make_native_wam``):
    rows of native traces (``kinds``; default the demonstrations) with a chunk of actions after them, as start states:
    both frames (``frames``), the WAM's 14-D state (``native_state``), and what the LIBERO text interface reads at
    reset (``image`` = the agentview frame, ``state`` = hand cm + gripper opening, ``object_offset`` /
    ``goal_offset`` = the goal object / target minus the hand in the VLM's move frame, cm), ``env_name``,
    ``instruction``. ``paths``: shards or comma-separated globs; ``tasks``: ``suite:id`` names or specs."""
    import glob as _glob

    from vlmrl.wam.data import EpisodeData, resolve_tasks
    if isinstance(paths, str):
        paths = [p for g in paths.split(",") for p in sorted(_glob.glob(g.strip())) if not p.endswith(".tmp.npz")
                 and ".latents-" not in p]
    data = EpisodeData.load(paths, images=False)
    if tasks:
        data = data.select(resolve_tasks(tasks) if isinstance(tasks, str) else list(tasks))
    st, ep = data.steps, data.steps["episode"]
    ok = np.isfinite(st["actions"]).all((1, 2)) & np.isin(np.asarray(data.eps["kind"])[ep], list(kinds))
    idx = np.nonzero(ok)[0]
    if max_records and len(idx) > max_records:
        idx = np.sort(np.random.default_rng(seed).choice(idx, max_records, replace=False))
    frames = _rows_frames(data, paths, idx)
    R = np.asarray(data.frame, np.float64)
    out = []
    for i in idx:
        e = int(ep[i])
        hand = st["eef"][i].astype(np.float64)
        objs = st["objects"][i].astype(np.float64)
        rel = lambda p: (R.T @ (p - hand)).astype(np.float32) if np.isfinite(p).all() else None
        ns = np.r_[st["eef"][i], st["rot"][i], st["fingers"][i], st["objects"][i].reshape(-1)].astype(np.float32)
        out.append({"frames": frames[i], "image": frames[i][0], "native_state": ns,
                    "state": np.r_[hand, np.clip(st["fingers"][i][0] / 4.0, 0, 1)].astype(np.float32),
                    "object_offset": rel(objs[0]), "goal_offset": rel(objs[1]), "env_name": str(data.eps["env_name"][e]),
                    "instruction": data.instruction(e), "episode": e, "t": int(st["t"][i]),
                    "demo": int(data.eps["demo"][e]) if "demo" in data.eps else -1,
                    # the gripper as last commanded before this row (LIBERO's sign; open at a trace's start)
                    "grip": float(np.sign(st["actions"][i - 1, -1, 6]) or -1.0) if i > 0 and ep[i - 1] == e
                    and np.isfinite(st["actions"][i - 1, -1, 6]) else -1.0})
    return out


def _rows_frames(data, paths, idx) -> dict:
    """{row: [agentview, wrist]} for rows ``idx`` of ``data`` (loaded without frames), read shard by shard."""
    from vlmrl.wam.data import EpisodeData  # noqa: F401
    want, base = {}, 0
    names = set(map(str, data.eps["env_name"]))
    chosen = set(int(i) for i in idx)
    for p in paths:
        with np.load(p, allow_pickle=False) as d:
            ok = np.nonzero(np.isin(np.asarray(d["ep_env_name"])[d["episode"]], sorted(names)))[0]
            rows = [j for j in range(len(ok)) if base + j in chosen]
            if rows:
                av, wr = d["agentview"], d["wrist"]
                for j in rows:
                    want[base + j] = [decode_jpeg(av[ok[j]]), decode_jpeg(wr[ok[j]])]
            base += len(ok)
    return want
