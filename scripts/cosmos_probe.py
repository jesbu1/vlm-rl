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
    frame = np.array([float(x) for x in a.frame_matrix.split(",")]).reshape(3, 3) if a.frame_matrix else a.frame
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
                still = lambda x: np.repeat(x[:1], g.steps + 1, 0)
                rows = droid_rows(still(g["pos"][j]), still(g["quat"][j]), np.full(g.steps, g["grip"][j][0]), n_act,
                                  a.fps, frame, a.open_is, scale=a.scale)
            else:
                rows = droid_rows(g["pos"][j], g["quat"][j], g["grip"][j], n_act, a.fps, frame, a.open_is,
                                  scale=a.scale)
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
    json.dump(aggregate(records, a.frames), open(os.path.splitext(a.out)[0] + "_summary.json", "w"), indent=1)
    print(summarize(records, a.frames))


def track_group(tracker, g: Group, ip: str, layout, a) -> dict:
    """Hand and object readouts from the agentview: the hand and one object per branch (the one it moved most if it
    moved any by more than ``--contact-cm``, else the BDDL goal's object) are tracked (CoTracker3, offline) from their
    projected start positions through every imagined video, and through the real one (the tracker's own error).
    ``D_hand[f][i][j]``: pixels from branch i's imagined hand to branch j's real (projected) hand at frame f;
    ``D_obj``: the same for branch i's object."""
    import torch
    cam = "agentview"
    key = slot_keys(layout)[cam]
    real = g.frames(key)
    imag = _imagined(ip, cam, g.K)
    h, w = real.shape[2:4]
    px = g[f"px_{key}"].astype(np.float64) * [w, h]               # (K, F, 1+M, 2) pixels
    if f"robot_px_{key}" in g.arrays:                              # the hand body (on the robot's surface)
        px[:, :, 0] = g[f"robot_px_{key}"][:, :, 0].astype(np.float64) * [w, h]
    names = [str(n) for n in g["obj_names"]]
    goal = str(g["goal"][0])
    contact = g.contact(a.contact_cm / 100.0)
    moved = g.moved_object()
    oi = np.array([int(moved[j]) if contact[j] or goal not in names else names.index(goal) for j in range(g.K)])
    F = min(real.shape[1], imag.shape[1])
    tracks = {"imag": np.zeros((g.K, F, 2, 2)), "real": np.zeros((g.K, F, 2, 2))}
    for j in range(g.K):
        q = np.stack([px[j, 0, 0], px[j, 0, 1 + oi[j]]])
        qs = torch.tensor(np.c_[np.zeros(2), q], dtype=torch.float32, device=a.device)[None]
        for which, vid in (("imag", imag[j, :F]), ("real", real[j, :F])):
            v = torch.as_tensor(vid, device=a.device).permute(0, 3, 1, 2)[None].float()
            with torch.no_grad():
                tr, _ = tracker(v, queries=qs)
            tracks[which][j] = tr[0].cpu().numpy()
    out = {"obj_index": oi.tolist(), "obj_names": names, "size": [w, h], "D_hand": {}, "D_obj": {},
           "track_err_hand": {}, "track_err_obj": {}, "move_hand": {}, "move_obj": {}}
    for f in a.frames:
        if f >= F:
            continue
        ih, io = tracks["imag"][:, f, 0], tracks["imag"][:, f, 1]
        rh = px[:, f, 0]                                           # (K, 2) real hands
        ro = np.stack([px[:, f, 1 + oi[i]] for i in range(g.K)], 0)  # (K_i, K_j, 2): branch i's object in branch j
        out["D_hand"][str(f)] = np.linalg.norm(ih[:, None] - rh[None], axis=-1).tolist()
        out["D_obj"][str(f)] = np.linalg.norm(io[:, None] - ro, axis=-1).tolist()
        out["track_err_hand"][str(f)] = np.linalg.norm(tracks["real"][:, f, 0] - rh, axis=-1).tolist()
        out["track_err_obj"][str(f)] = np.linalg.norm(tracks["real"][:, f, 1] - ro[np.arange(g.K), np.arange(g.K)],
                                                      axis=-1).tolist()
        out["move_hand"][str(f)] = np.linalg.norm(rh - px[:, 0, 0], axis=-1).tolist()
        out["move_obj"][str(f)] = np.linalg.norm(ro[np.arange(g.K), np.arange(g.K)]
                                                 - px[np.arange(g.K), 0, 1 + oi], axis=-1).tolist()
    return out


def _pool(rs, get, rows_of=None):
    """Pool own-closer / top-1 over groups: ``get(r)`` -> a distance matrix or None; ``rows_of(r)`` -> the rows to
    score (default all)."""
    from vlmrl.cosmos import metrics as M
    s = n = 0.0
    t1 = []
    for r in rs:
        D = get(r)
        if D is None:
            continue
        D = np.asarray(D, np.float64)
        rows = rows_of(r) if rows_of else None
        if rows is not None and not len(rows):
            continue
        oc, k = M.own_closer(D, rows)
        if k:
            s, n = s + oc * k, n + k
            t1.append(M.top1(D, rows)[0])
    return (s / n if n else float("nan")), int(n), (float(np.mean(t1)) if t1 else float("nan"))


def aggregate(records, frames, views=("agentview", "robot0_eye_in_hand", "sideview")) -> dict:
    """{split: {key: {own, n, top1, own_contact, n_contact, own_free, n_free}}} for image distances per view and frame
    (``<view>/<dist>/f<f>``) and the tracked readouts (``track/hand/f<f>``, ``track/obj/f<f>``)."""
    out = {}
    contact_rows = lambda r: [i for i, c in enumerate(r["contact"]) if c]
    free_rows = lambda r: [i for i, c in enumerate(r["contact"]) if not c]
    for sp in sorted({r["split"] for r in records}) + ["all"]:
        rs = [r for r in records if sp == "all" or r["split"] == sp]
        res = {"groups": len(rs), "branches": sum(r["K"] for r in rs), "contact": sum(sum(r["contact"]) for r in rs)}
        getters = {}
        for v in views:
            for f in frames:
                for dist in ("mae", "psnr", "dino", "lpips"):
                    def get(r, v=v, f=f, dist=dist):
                        D = r["views"].get(v, {}).get(str(f), {}).get("D", {}).get(dist)
                        return None if D is None else (-np.asarray(D) if dist == "psnr" else D)
                    getters[f"{v}/{dist}/f{f}"] = get
        for f in frames:
            getters[f"track/hand/f{f}"] = lambda r, f=f: r.get("track", {}).get("D_hand", {}).get(str(f))
            getters[f"track/obj/f{f}"] = lambda r, f=f: r.get("track", {}).get("D_obj", {}).get(str(f))
        for k, get in getters.items():
            own, n, t1 = _pool(rs, get)
            if not n:
                continue
            oc, nc, _ = _pool(rs, get, contact_rows)
            of, nf, _ = _pool(rs, get, free_rows)
            res[k] = {"own": own, "n": n, "top1": t1, "own_contact": oc, "n_contact": nc, "own_free": of, "n_free": nf}
        for v in views:
            for f in frames:
                pv = [r["views"][v][str(f)] for r in rs if str(f) in r["views"].get(v, {})]
                if pv:
                    res[f"{v}/spread/f{f}"] = {"imag": float(np.mean([x["spread_imag"] for x in pv])),
                                               "real": float(np.mean([x["spread_real"] for x in pv]))}
                    own_psnr = [np.diag(np.asarray(x["D"]["psnr"])) for x in pv]
                    res[f"{v}/psnr_own/f{f}"] = float(np.mean(np.concatenate(own_psnr)))
                    res[f"{v}/psnr_start/f{f}"] = float(np.mean(np.concatenate([x["start"]["psnr"] for x in pv])))
        for f in frames:
            tr = [r["track"] for r in rs if "track" in r and str(f) in r["track"]["D_hand"]]
            if tr:
                own_h = np.concatenate([np.diag(np.asarray(t["D_hand"][str(f)])) for t in tr])
                own_o = np.concatenate([np.diag(np.asarray(t["D_obj"][str(f)])) for t in tr])
                res[f"track/err/f{f}"] = {
                    "hand_imag_px": float(np.median(own_h)), "obj_imag_px": float(np.median(own_o)),
                    "hand_tracker_px": float(np.median(np.concatenate([t["track_err_hand"][str(f)] for t in tr]))),
                    "obj_tracker_px": float(np.median(np.concatenate([t["track_err_obj"][str(f)] for t in tr]))),
                    "hand_move_px": float(np.median(np.concatenate([t["move_hand"][str(f)] for t in tr]))),
                    "obj_move_px": float(np.median(np.concatenate([t["move_obj"][str(f)] for t in tr])))}
        out[sp] = res
    return out


def summarize(records, frames) -> str:
    agg = aggregate(records, frames)
    lines = []
    for sp, res in agg.items():
        lines.append(f"== {sp}: {res['groups']} groups, {res['branches']} branches ({res['contact']} contact)")
        for k, v in res.items():
            if isinstance(v, dict) and "own" in v:
                lines.append(f"  {k:34s} own {v['own']:.2f} (n {v['n']}) top1 {v['top1']:.2f} | contact "
                             f"{v['own_contact']:.2f} (n {v['n_contact']}) | free {v['own_free']:.2f} "
                             f"(n {v['n_free']})")
            elif isinstance(v, dict):
                lines.append(f"  {k:34s} " + " ".join(f"{a} {b:.2f}" for a, b in v.items()))
            elif isinstance(v, float):
                lines.append(f"  {k:34s} {v:.2f}")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("imagine")
    q.add_argument("--groups", required=True)
    q.add_argument("--layout", default="droid", choices=sorted(LAYOUTS))
    q.add_argument("--frame", default="hand", choices=["link8", "hand", "fit"])
    q.add_argument("--scale", type=float, default=1.0, help="translation scale (1: the best in calibration)")
    q.add_argument("--frame-matrix", default=None,
                   help="9 comma-separated numbers, row-major (as --frame-matrix=...): a post-rotation for --frame")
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
