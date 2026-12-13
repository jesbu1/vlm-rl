"""Episodes of Flex-π's LIBERO dataset (``flex-pi/libero_mujoco3.3.2_depth``: LeRobot v2.1, one dataset per suite,
RGB and FFV1 depth of the agentview and wrist cameras at 512x512, 20 fps, 8-D state, 7-D actions).

Frames are in the dataset's orientation (LIBERO's renders rotated 180 degrees, as Flex-π sees them). Decoding shells
out to ``ffmpeg`` (AV1 RGB, FFV1 gray16le depth). ``offline_records`` turns episodes into start states for
``vlmrl.envs.libero_wam`` (frames, state, instruction, the recorded next actions as the reference).
"""
from __future__ import annotations

import json
import os
import subprocess
from functools import lru_cache

import numpy as np

CAMS = ("cam_high", "cam_left_wrist")


def suite_dir(root: str, suite: str) -> str:
    return os.path.join(os.path.expanduser(root), f"{suite}_no_noops_lerobot")


@lru_cache(maxsize=16)
def meta(root: str, suite: str) -> dict:
    d = suite_dir(root, suite)
    info = json.load(open(os.path.join(d, "meta", "info.json")))
    tasks = {json.loads(l)["task_index"]: json.loads(l)["task"] for l in open(os.path.join(d, "meta", "tasks.jsonl"))}
    eps = [json.loads(l) for l in open(os.path.join(d, "meta", "episodes.jsonl"))]
    return {"info": info, "tasks": tasks, "episodes": eps}


def _ffmpeg(path: str, pix: str, size: int | None, channels: int, dtype) -> np.ndarray:
    vf = ["-vf", f"scale={size}:{size}:flags=area"] if size else []
    raw = subprocess.check_output(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", path, *vf, "-f", "rawvideo",
                                   "-pix_fmt", pix, "-"])
    s = size or 512
    return np.frombuffer(raw, dtype=dtype).reshape(-1, s, s, channels) if channels > 1 else \
        np.frombuffer(raw, dtype=dtype).reshape(-1, s, s)


def episode(root: str, suite: str, index: int, depth: bool = True, size: int | None = None) -> dict:
    """One episode: ``rgb`` / ``depth`` {cam: (T, S, S, 3) uint8 / (T, S, S) uint16 mm}, ``state`` (T, 8),
    ``action`` (T, 7), ``instruction``. ``size`` rescales the frames (default 512)."""
    import pandas as pd
    d, m = suite_dir(root, suite), meta(root, suite)
    chunk = index // m["info"]["chunks_size"]
    df = pd.read_parquet(os.path.join(d, "data", f"chunk-{chunk:03d}", f"episode_{index:06d}.parquet"))
    out = {"state": np.stack(df["observation.state"].values).astype(np.float32),
           "action": np.stack(df["action"].values).astype(np.float32),
           "instruction": m["tasks"][int(df["task_index"].iloc[0])], "suite": suite, "episode": index,
           "task_index": int(df["task_index"].iloc[0]), "rgb": {}, "depth": {}}
    for cam in CAMS:
        out["rgb"][cam] = _ffmpeg(os.path.join(d, "videos", f"chunk-{chunk:03d}", f"observation.images.{cam}",
                                               f"episode_{index:06d}.mp4"), "rgb24", size, 3, np.uint8)
        if depth:
            out["depth"][cam] = _ffmpeg(os.path.join(d, "videos", f"chunk-{chunk:03d}", f"observation.depth_ffv1.{cam}",
                                                     f"episode_{index:06d}.mkv"), "gray16le", size, 1, np.uint16)
    T = min(len(out["state"]), *(len(v) for v in out["rgb"].values()))
    for k in ("rgb", "depth"):
        out[k] = {c: v[:T] for c, v in out[k].items()}
    out["state"], out["action"] = out["state"][:T], out["action"][:T]
    return out


def episodes_of_task(root: str, suite: str, task_index: int) -> list[int]:
    """Episode indices of one task (by its instruction's index in ``tasks.jsonl``)."""
    m = meta(root, suite)
    want = m["tasks"][task_index]
    return [e["episode_index"] for e in m["episodes"] if want in e["tasks"]]


def task_index(root: str, suite: str, instruction: str) -> int:
    """The dataset's index of the task with this instruction (the datasets number tasks in another order than the
    benchmark)."""
    idx = [k for k, v in meta(root, suite)["tasks"].items() if v == instruction]
    assert idx, f"no {suite} dataset task {instruction!r}"
    return int(idx[0])


def env_action(a: np.ndarray) -> np.ndarray:
    """Dataset actions (gripper 1 open, 0 close) -> LIBERO env actions (gripper -1 open, +1 close)."""
    a = np.array(a, np.float32, copy=True)
    a[..., 6] = 1.0 - 2.0 * a[..., 6]
    return a
