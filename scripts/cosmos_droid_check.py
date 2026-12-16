"""In-domain control for the LIBERO probe: does Cosmos3-Edge follow the actions it is given on DROID itself (its
training embodiment, ``droid_lerobot``)? On the cosmos-framework's bundled DROID episode (LeRobot format: three
640x360 cameras, cartesian state, gripper actions, 15 fps), from windows of 16 transitions: the conditioning frame
tiled as DROID's ``concat_view`` (wrist on top, the two exterior cameras below at half size, 640 x 540) and the
window's true actions (``DROIDLeRobotDataset``'s ``midtrain`` rows: framewise deltas of the cartesian pose post-rotated
to OpenCV, rot6d, gripper flipped to 1 = open, quantile-normalized, clamped), against the same start frame under
another window's actions, the time-reversed actions and no motion, all with the same seed. Scored: is the imagined
last frame closer to the real one under the true actions than under the others (chance 0.5)?

    python scripts/cosmos_droid_check.py --root <dir with data.parquet, tasks.parquet, <camera>.mp4> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vlmrl.cosmos.actions import TO_OPENCV, framewise_deltas, normalize  # noqa: E402
from vlmrl.cosmos.canvas import Layout, Slot  # noqa: E402

CAMS = ("wrist_image_left", "exterior_image_1_left", "exterior_image_2_left")
LAYOUT = Layout("droid_native", 640, 540, (Slot("wrist", 0, 0, 640, 360), Slot("ext1", 0, 360, 320, 180),
                                           Slot("ext2", 320, 360, 320, 180)), "concat_view")
ROWS_OUT = 528                       # the pipeline decodes content // 16 * 16 rows


def euler_xyz_to_mat(e: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation as R
    return R.from_euler("xyz", e).as_matrix()


def rows_from_states(st: np.ndarray, grip: np.ndarray) -> np.ndarray:
    """Cartesian states (n + 1, 6: xyz, euler xyz) and gripper actions (n,) -> normalized 10-D rows."""
    st = np.asarray(st, np.float64)
    R = euler_xyz_to_mat(st[:, 3:6]) @ TO_OPENCV
    pose = framewise_deltas(st[:, :3], R)
    g = 1.0 - np.asarray(grip, np.float64).reshape(-1, 1)               # droid_plus releases: flipped to 1 = open
    return normalize(np.concatenate([pose, g], -1)).astype(np.float32)


def droid_window_rows(cart: np.ndarray, grip: np.ndarray, t0: int, n: int = 16) -> np.ndarray:
    """Rows for transitions t0 .. t0 + n - 1 (states t0 .. t0 + n)."""
    return rows_from_states(cart[t0:t0 + n + 1], grip[t0:t0 + n])


def canvas(frames: dict, t: int) -> np.ndarray:
    from PIL import Image
    out = np.zeros((LAYOUT.height, LAYOUT.width, 3), np.uint8)
    for cam, slot in zip(CAMS, LAYOUT.slots):
        im = frames[cam][t]
        if im.shape[:2] != (slot.h, slot.w):
            im = np.asarray(Image.fromarray(im).resize((slot.w, slot.h), Image.BILINEAR))
        out[slot.y:slot.y + slot.h, slot.x:slot.x + slot.w] = im
    return out


def views(frame: np.ndarray) -> dict:
    return {"wrist": frame[:360], "ext1": frame[360:ROWS_OUT, :320], "ext2": frame[360:ROWS_OUT, 320:]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--stride", type=int, default=32)
    p.add_argument("--max-windows", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    import imageio.v3 as iio
    import pyarrow.parquet as pq

    from vlmrl.cosmos import metrics as M
    from vlmrl.cosmos.model import CosmosFD
    tab = pq.read_table(os.path.join(a.root, "data.parquet")).to_pydict()
    cart = np.asarray(tab["observation.state.cartesian_position"], np.float64)
    grip = np.asarray(tab["action.gripper_position"], np.float64).reshape(-1)
    tasks = pq.read_table(os.path.join(a.root, "tasks.parquet")).to_pandas()
    prompt = str(tasks.index[0]) if "task" not in tasks.columns else str(tasks["task"].iloc[0])
    frames = {c: iio.imread(os.path.join(a.root, c + ".mp4")) for c in CAMS}
    T = min(len(cart), *(len(v) for v in frames.values()))
    print("frames", T, {c: v.shape for c, v in frames.items()}, "prompt", prompt, flush=True)
    model = CosmosFD(device="cuda")
    feat = M.FeatureDistance(device="cuda")
    t0s = list(range(0, T - 17, a.stride))[: a.max_windows]
    os.makedirs(a.out, exist_ok=True)
    res = []
    for k, t0 in enumerate(t0s):
        tw = t0s[(k + len(t0s) // 2) % len(t0s)]
        true = droid_window_rows(cart, grip, t0)
        variants = {"true": true, "other": droid_window_rows(cart, grip, tw),
                    "reversed": rows_from_states(cart[t0:t0 + 17][::-1], grip[t0:t0 + 16][::-1]),
                    "still": rows_from_states(np.repeat(cart[t0:t0 + 1], 17, 0), np.repeat(grip[t0:t0 + 1], 16))}
        c0 = canvas(frames, t0)
        real = {f: views(canvas(frames, t0 + f)) for f in (8, 16)}
        out = {"t0": t0, "other_t0": tw}
        imag = {}
        for name, rows in variants.items():
            v, _ = model.chunk(c0, rows, prompt, LAYOUT, fps=15.0, seed=a.seed)
            imag[name] = {f: views(v[f]) for f in (8, 16)}
        for f in (8, 16):
            for view in ("wrist", "ext1", "ext2"):
                R_ = real[f][view]
                names = list(variants)
                ims = [imag[n][f][view] for n in names]
                d = {"mae": [M.mae(i, R_) for i in ims], "dino": feat.dino_matrix(ims, [R_])[:, 0].tolist(),
                     "lpips": feat.lpips_matrix(ims, [R_])[:, 0].tolist()}
                out[f"{view}/f{f}"] = {m: dict(zip(names, vals)) for m, vals in d.items()}
        out["real_motion_mae_f16"] = {v: M.mae(views(c0)[v], real[16][v]) for v in ("wrist", "ext1")}
        res.append(out)
        print(t0, json.dumps({k: out[k] for k in ("wrist/f16", "ext1/f16")}), flush=True)
        if k < 4:
            from PIL import Image
            row = np.concatenate([c0[:ROWS_OUT], canvas(frames, t0 + 16)[:ROWS_OUT]]
                                 + [np.concatenate([imag[n][16]["wrist"], np.concatenate(
                                     [imag[n][16]["ext1"], imag[n][16]["ext2"]], 1)], 0) for n in variants], 1)
            Image.fromarray(row).resize((row.shape[1] // 2, row.shape[0] // 2)).save(
                os.path.join(a.out, f"window_{t0:04d}.jpg"), quality=90)
    summary = {}
    for key in [k for k in res[0] if "/" in k]:
        for m in ("mae", "dino", "lpips"):
            for other in ("other", "reversed", "still"):
                wins = [float(r[key][m]["true"] < r[key][m][other]) for r in res]
                summary[f"{key}/{m}/true<{other}"] = float(np.mean(wins))
    summary["windows"] = len(res)
    json.dump({"windows": res, "summary": summary}, open(os.path.join(a.out, "droid_check.json"), "w"), indent=1)
    for k, v in summary.items():
        print(f"{k:40s} {v:.2f}" if isinstance(v, float) else f"{k} {v}")


if __name__ == "__main__":
    main()
