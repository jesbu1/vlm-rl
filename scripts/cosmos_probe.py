"""Does Cosmos3-Edge imagine the outcome of the actions it is given? Probe on counterfactual branch groups
(``scripts/cosmos_branches.py``: one state, K moves executed for real).

``imagine``: for every branch, the group's first frame (tiled as ``--layout``) and the branch's executed hand
trajectory as DROID-domain action rows (``vlmrl.cosmos.actions``), rolled out ``--chunks`` 16-action chunks at 15 fps
with the same seed for every branch of a group (so only the actions differ). Saves the imagined views at the real
renders' times (every 4 native steps = every 3 generated frames) as ``<out>/<group>.npz``.

``score``: distance matrices ``D[i, j] = d(imagined_i, real_j)`` per view, frame and distance (mean absolute pixel,
PSNR, DINOv2 patch cosine, LPIPS), then own-closer (chance 0.5), top-1 (chance 1/K) and spread, overall and on
contact rows (branches that moved an object by more than 1 cm). ``--track`` adds hand / object readouts by tracking
their projected start positions through the imagined and the real videos (CoTracker3).

    python scripts/cosmos_probe.py imagine --groups '<dir>/*.npz' --layout droid --out <dir> --gpu 0 --shard 0/4
    python scripts/cosmos_probe.py score --groups '<dir>/*.npz' --imagined <dir> --out <dir>/scores.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vlmrl.cosmos.actions import CHUNK, DROID_FPS, chunks, droid_rows  # noqa: E402
from vlmrl.cosmos.canvas import LAYOUTS, compose, split  # noqa: E402
from vlmrl.cosmos.data import Group, decode_jpeg, encode_jpeg  # noqa: E402

FRAME_STRIDE = 3          # generated frames per real render (4 native steps at 20 Hz = 3 frames at 15 fps)


def group_paths(spec: str) -> list[str]:
    return sorted(p for g in spec.split(",") for p in glob.glob(g.strip()) if not p.endswith(".tmp.npz"))


def slot_keys(layout) -> dict[str, str]:
    return {s.camera: f"{s.camera}_{s.w}x{s.h}" for s in layout.slots}


def cmd_imagine(a):
    from vlmrl.cosmos.model import CosmosFD
    layout = LAYOUTS[a.layout]
    keys = slot_keys(layout)
    paths = group_paths(a.groups)
    i, n = (int(x) for x in a.shard.split("/"))
    paths = paths[i::n][: a.max_groups or None]
    os.makedirs(a.out, exist_ok=True)
    model = CosmosFD(device="cuda", steps=a.steps)
    n_act = CHUNK * a.chunks
    for p in paths:
        name = os.path.splitext(os.path.basename(p))[0]
        dst = os.path.join(a.out, name + ".npz")
        if os.path.exists(dst):
            continue
        g = Group.load(p)
        views0 = {cam: g.frames(key)[0, 0] for cam, key in keys.items()}
        canvas0 = compose(layout, views0)
        prompt = a.prompt if a.prompt is not None else str(g.meta.get("instruction", ""))
        t0 = time.time()
        imag = {cam: [] for cam in keys}
        rows_all = []
        for j in range(g.K):
            if a.actions == "zero":
                rows = droid_rows(np.repeat(g["pos"][j][:1], g.steps + 1, 0), np.repeat(g["quat"][j][:1], g.steps + 1, 0),
                                  np.full(g.steps, g["grip"][j][0]), n_act, a.fps, a.frame, a.open_is)
            else:
                rows = droid_rows(g["pos"][j], g["quat"][j], g["grip"][j], n_act, a.fps, a.frame, a.open_is)
            rows_all.append(rows)
            video = model.rollout(canvas0, chunks(rows), prompt, layout, a.fps, seed=a.seed)
            for k in range(0, len(video), FRAME_STRIDE):
                v = split(layout, video[k])
                for cam in keys:
                    imag[cam].append(encode_jpeg(v[cam]))
        out = {f"imag_{cam}": np.array(v, dtype=bytes) for cam, v in imag.items()}
        out["rows"] = np.stack(rows_all)
        out["layout"] = np.asarray(a.layout)
        out["config"] = np.asarray(json.dumps(vars(a)))
        np.savez_compressed(dst + ".tmp.npz", **out)
        os.replace(dst + ".tmp.npz", dst)
        print(f"{name}: {g.K} branches, {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------- scoring

def _imagined(path: str, cam: str, K: int) -> np.ndarray:
    with np.load(path) as z:
        blobs = z[f"imag_{cam}"]
    F = len(blobs) // K
    return np.stack([decode_jpeg(b) for b in blobs]).reshape(K, F, *decode_jpeg(blobs[0]).shape)


def cmd_score(a):
    from vlmrl.cosmos import metrics as M
    feat = None if a.no_features else M.FeatureDistance(device=a.device)
    tracker = None
    if a.track:
        import torch
        tracker = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline").to(a.device).eval()
    records = []
    for p in group_paths(a.groups):
        name = os.path.splitext(os.path.basename(p))[0]
        ip = os.path.join(a.imagined, name + ".npz")
        if not os.path.exists(ip):
            continue
        g = Group.load(p)
        with np.load(ip) as z:
            layout = LAYOUTS[str(z["layout"])]
        keys = slot_keys(layout)
        contact = g.contact(a.contact_cm / 100.0)
        rec = {"group": name, "split": g.meta.get("split"), "suite": g.meta.get("suite"),
               "task_id": int(g.meta.get("task_id", -1)), "K": g.K, "contact": contact.tolist(),
               "kinds": [str(k) for k in g["kinds"]], "success": g["success"].tolist(), "views": {}}
        for cam, key in keys.items():
            real = g.frames(key)                                    # (K, F, h, w, 3)
            imag = _imagined(ip, cam, g.K)                          # (K, F', h, w, 3)
            F = min(real.shape[1], imag.shape[1])
            per = {}
            for f in a.frames:
                if f >= F:
                    continue
                R, I = real[:, f], imag[:, f]
                mats = {"mae": M.matrix(I, R, M.mae), "psnr": -M.matrix(I, R, M.neg_psnr)}
                if feat is not None:
                    mats["dino"] = feat.dino_matrix(I, R)
                    mats["lpips"] = feat.lpips_matrix(I, R)
                start = {"mae": [M.mae(real[j, 0], real[j, f]) for j in range(g.K)],
                         "psnr": [M.psnr(real[j, 0], real[j, f]) for j in range(g.K)]}
                sp = M.spread(list(I), list(R))
                per[str(f)] = {"D": {k: v.tolist() for k, v in mats.items()}, "start": start,
                               "spread_imag": sp[0], "spread_real": sp[1]}
            rec["views"][cam] = per
        if tracker is not None:
            rec["track"] = track_group(tracker, g, ip, layout, a)
        records.append(rec)
        print(name, flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(records, open(a.out, "w"))
    print(summarize(records, a.frames))


def track_group(tracker, g: Group, ip: str, layout, a) -> dict:
    """Track the hand and the most-moved object (per branch; the goal object if none moved) from their projected start
    positions through each branch's imagined and real agentview videos; returns per branch the end points (pixels of
    the agentview slot) and the real (projected) end points."""
    import torch
    cam = "agentview"
    key = slot_keys(layout)[cam]
    real = g.frames(key)
    imag = _imagined(ip, cam, g.K)
    px = g[f"px_{key}"]                                            # (K, F, 1+M, 2)
    h, w = real.shape[2:4]
    names = [str(n) for n in g["obj_names"]]
    goal = str(g["goal"][0]) if str(g["goal"][0]) in names else None
    moved = g.moved_object()
    out = {"hand": {"imag": [], "real_track": [], "real_proj": []}, "obj": {"imag": [], "real_track": [], "real_proj": []},
           "obj_index": []}
    F = min(real.shape[1], imag.shape[1])
    for j in range(g.K):
        oi = int(moved[j]) if g.contact()[j] or goal is None else names.index(goal)
        q = np.stack([px[j, 0, 0], px[j, 0, 1 + oi]]) * [w, h]       # (2, 2) start pixels
        qs = torch.tensor(np.c_[np.zeros(2), q], dtype=torch.float32, device=a.device)[None]
        for which, vid in (("imag", imag[j, :F]), ("real_track", real[j, :F])):
            v = torch.as_tensor(vid, device=a.device).permute(0, 3, 1, 2)[None].float()
            with torch.no_grad():
                tr, _ = tracker(v, queries=qs)
            end = tr[0, :, :, :].cpu().numpy()                         # (F, 2, 2)
            out["hand"][which].append(end[:, 0].tolist())
            out["obj"][which].append(end[:, 1].tolist())
        out["hand"]["real_proj"].append((px[j, :F, 0] * [w, h]).tolist())
        out["obj"]["real_proj"].append((px[j, :F, 1 + oi] * [w, h]).tolist())
        out["obj_index"].append(oi)
    return out


def summarize(records, frames, views=("agentview", "robot0_eye_in_hand", "sideview")) -> str:
    """A text table: own-closer / top-1 per split, view, frame and distance; overall and contact rows."""
    from vlmrl.cosmos import metrics as M
    lines = []
    splits = sorted({r["split"] for r in records})
    for sp in splits + ["all"]:
        rs = [r for r in records if sp == "all" or r["split"] == sp]
        nb = sum(r["K"] for r in rs)
        nc = sum(sum(r["contact"]) for r in rs)
        lines.append(f"== {sp}: {len(rs)} groups, {nb} branches ({nc} contact)")
        for v in views:
            for f in frames:
                cells = []
                for dist in ("mae", "psnr", "dino", "lpips"):
                    s_all = s_con = 0.0
                    n_all = n_con = 0
                    t_all = []
                    for r in rs:
                        per = r["views"].get(v, {}).get(str(f))
                        if not per or dist not in per["D"]:
                            continue
                        D = np.asarray(per["D"][dist], np.float64)
                        D = -D if dist == "psnr" else D
                        oc, n = M.own_closer(D)
                        s_all += oc * n
                        n_all += n
                        rows = [i for i, c in enumerate(r["contact"]) if c]
                        if rows:
                            oc, n = M.own_closer(D, rows)
                            s_con += oc * n
                            n_con += n
                        t_all.append(M.top1(D)[0])
                    if n_all:
                        cells.append(f"{dist} {s_all / n_all:.2f}/{(s_con / n_con if n_con else float('nan')):.2f}"
                                     f" t1 {np.mean(t_all):.2f}")
                spi = [r["views"][v][str(f)]["spread_imag"] for r in rs if str(f) in r["views"].get(v, {})]
                spr = [r["views"][v][str(f)]["spread_real"] for r in rs if str(f) in r["views"].get(v, {})]
                if cells:
                    lines.append(f"  {v:20s} f{f:<2d} " + " | ".join(cells)
                                 + f" | spread imag {np.mean(spi):.1f} real {np.mean(spr):.1f}")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("imagine")
    q.add_argument("--groups", required=True)
    q.add_argument("--layout", default="droid", choices=sorted(LAYOUTS))
    q.add_argument("--frame", default="link8", choices=["link8", "hand"])
    q.add_argument("--open-is", type=float, default=1.0)
    q.add_argument("--fps", type=float, default=DROID_FPS)
    q.add_argument("--chunks", type=int, default=2)
    q.add_argument("--steps", type=int, default=30)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--actions", default="real", choices=["real", "zero"])
    q.add_argument("--prompt", default=None, help="override the instruction")
    q.add_argument("--shard", default="0/1")
    q.add_argument("--max-groups", type=int, default=0)
    q.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--groups", required=True)
    s.add_argument("--imagined", required=True)
    s.add_argument("--frames", type=int, nargs="+", default=[5, 10])
    s.add_argument("--contact-cm", type=float, default=1.0)
    s.add_argument("--no-features", action="store_true")
    s.add_argument("--track", action="store_true")
    s.add_argument("--device", default="cuda")
    s.add_argument("--out", required=True)
    a = p.parse_args()
    {"imagine": cmd_imagine, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
