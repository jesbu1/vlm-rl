"""How does Cosmos3-Edge read LIBERO motion? Inverse dynamics on LIBERO videos (branch groups rendered every native
step: ``cosmos_branches.py --frame-every 1``): for 16-transition windows at 15 fps (the nearest native step to each
frame), the model's predicted DROID-domain rows against the true hand motion between the same frames. The predicted
translations are fitted to the true ones in the hand frame (``actions.fit_frame``: rotation + scale, R^2); the fitted
rotation is the action frame the model perceives LIBERO in (compare ``actions.FRAMES``). The same on the bundled
DROID episode (``--droid-root``) checks the inverse-dynamics path itself (there the fit should be the identity).

    python scripts/cosmos_idcal.py --groups '<dir>/*.npz' --out <dir> [--droid-root <dir>]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vlmrl.cosmos.actions import FRAMES, denormalize, fit_frame, quat_xyzw_to_mat  # noqa: E402
from vlmrl.cosmos.canvas import LAYOUTS, compose  # noqa: E402
from vlmrl.cosmos.data import Group  # noqa: E402


def window_steps(k0: int, n: int = 16) -> np.ndarray:
    return np.round(np.arange(k0, k0 + n + 1) * 4 / 3).astype(int)


def true_motion(g: Group, j: int, steps: np.ndarray) -> dict:
    p = g["pos"][j][steps].astype(np.float64)
    R = quat_xyzw_to_mat(g["quat"][j][steps])
    d_hand = np.einsum("nji,nj->ni", R[:-1], p[1:] - p[:-1])
    rot = np.einsum("nji,njk->nik", R[:-1], R[1:])
    return {"d_hand": d_hand, "rot_hand": rot, "grip": g["grip"][j][np.minimum(steps[:-1], g.steps - 1)]}


def report(pred_rows: np.ndarray, d_true: np.ndarray, grip_true=None, label: str = "") -> dict:
    raw = denormalize(pred_rows)
    pt = raw[:, :3]
    M, s, r2 = fit_frame(pt, d_true)
    out = {"label": label, "n": int(len(pt)), "M": M.round(3).tolist(), "scale": s, "r2": r2,
           "corr_per_axis": [float(np.corrcoef(pt[:, i], (s * d_true @ M)[:, i])[0, 1]) for i in range(3)],
           "pred_speed_cm": float(np.linalg.norm(pt, axis=1).mean() * 100),
           "true_speed_cm": float(np.linalg.norm(d_true, axis=1).mean() * 100)}
    for name, F in FRAMES.items():          # fixed hypotheses: pred ~ s (d_hand @ M_h)
        Mh = F
        pred_h = d_true @ Mh
        s_h = float((pt * pred_h).sum() / max((pred_h ** 2).sum(), 1e-12))
        res = pt - s_h * pred_h
        out[f"r2_{name}"] = 1.0 - float((res ** 2).sum() / max(((pt - pt.mean(0)) ** 2).sum(), 1e-12))
        out[f"scale_{name}"] = s_h
    if grip_true is not None:
        g = raw[:, 9]
        closed = np.asarray(grip_true) > 0
        out["grip_pred_mean_open"] = float(g[~closed].mean()) if (~closed).any() else None
        out["grip_pred_mean_closed"] = float(g[closed].mean()) if closed.any() else None
    return out


def run_libero(model, a) -> dict:
    layout = LAYOUTS[a.layout]
    keys = {s.camera: f"{s.camera}_{s.w}x{s.h}" for s in layout.slots}
    preds, trues, grips, per = [], [], [], []
    for p in sorted(glob.glob(a.groups))[: a.max_groups or None]:
        g = Group.load(p)
        frames = {cam: g.frames(key) for cam, key in keys.items()}
        prompt = str(g.meta.get("instruction", ""))
        for j in range(g.K):
            for k0 in (0, 16):
                steps = window_steps(k0)
                if steps[-1] >= frames[layout.slots[0].camera].shape[1]:
                    continue
                video = [compose(layout, {cam: frames[cam][j, s] for cam in keys}) for s in steps]
                rows = model.inverse(np.stack(video), prompt, layout, fps=15.0, seed=a.seed)
                tm = true_motion(g, j, steps)
                preds.append(rows)
                trues.append(tm["d_hand"])
                grips.append(tm["grip"])
                per.append({"group": os.path.basename(p), "branch": j, "k0": k0, "kind": str(g["kinds"][j]),
                            "pred": rows.tolist(), "d_hand": tm["d_hand"].tolist(), "grip": tm["grip"].tolist()})
        print(p, len(per), flush=True)
    P, D, G = np.concatenate(preds), np.concatenate(trues), np.concatenate(grips)
    moving = np.linalg.norm(D, axis=1) > 0.002                                  # frames where the hand moves
    return {"all": report(P, D, G, "libero all"), "moving": report(P[moving], D[moving], G[moving], "libero moving"),
            "windows": per}


def run_droid(model, a) -> dict:
    import imageio.v3 as iio
    import pyarrow.parquet as pq

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from cosmos_droid_check import CAMS, LAYOUT, canvas, rows_from_states
    tab = pq.read_table(os.path.join(a.droid_root, "data.parquet")).to_pydict()
    cart = np.asarray(tab["observation.state.cartesian_position"], np.float64)
    grip = np.asarray(tab["action.gripper_position"], np.float64).reshape(-1)
    frames = {c: iio.imread(os.path.join(a.droid_root, c + ".mp4")) for c in CAMS}
    T = min(len(cart), *(len(v) for v in frames.values()))
    preds, trues, gr = [], [], []
    for t0 in list(range(0, T - 17, 32))[:20]:
        video = np.stack([canvas(frames, t) for t in range(t0, t0 + 17)])
        rows = model.inverse(video, "", LAYOUT, fps=15.0, seed=a.seed)
        preds.append(rows)
        trues.append(denormalize(rows_from_states(cart[t0:t0 + 17], grip[t0:t0 + 16]))[:, :3])
        gr.append(1.0 - grip[t0:t0 + 16])
    P, D = np.concatenate(preds), np.concatenate(trues)
    out = report(P, D, None, "droid")
    G = np.concatenate(gr)
    out["grip_corr"] = float(np.corrcoef(denormalize(P)[:, 9], G)[0, 1])        # truth: 1 = open
    out["grip_pred_mean_open"] = float(denormalize(P)[G > 0.5, 9].mean()) if (G > 0.5).any() else None
    out["grip_pred_mean_closed"] = float(denormalize(P)[G <= 0.5, 9].mean()) if (G <= 0.5).any() else None
    return {"droid": out}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--groups", required=True)
    p.add_argument("--droid-root", default=None)
    p.add_argument("--max-groups", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--layout", default="droid", choices=sorted(LAYOUTS))
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from vlmrl.cosmos.model import CosmosFD
    model = CosmosFD(device="cuda")
    os.makedirs(a.out, exist_ok=True)
    res = {}
    if a.droid_root:
        res.update(run_droid(model, a))
        print(json.dumps(res["droid"], indent=1), flush=True)
    res.update(run_libero(model, a))
    json.dump(res, open(os.path.join(a.out, "idcal.json"), "w"))
    for k in ("droid", "all", "moving"):
        if k in res:
            print(json.dumps(res[k], indent=1))


if __name__ == "__main__":
    main()
