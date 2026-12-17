"""Convert Flex-π-steered traces (``scripts/flexpi_collect.py``, recorded by ``vlmrl.flexpi.server``) into the native
chunk WAM's shards (the format of ``vlmrl/wam/native.py``: one row every ``BLOCK`` = 4 native 20 Hz steps, with the
``BLOCK`` actions executed from it; 128x128 upright JPEG frames, box-downsampled from the 256 renders), from what
the server recorded, without re-simulating: the hand's state at every row, the BDDL goal's first object and target
(``objects``), LIBERO's success.

A shard ``<name>.npz`` holds exactly the native keys, so it mixes with any other native shard. What a world model of
the steered policy needs besides sits in ``<name>.npz.extras`` (an npz file under another name, which shard globs do
not pick up; ``load_extras``), row for row and episode for episode:

=====================  =====================  ==============================================================
key                    shape / dtype          content
=====================  =====================  ==============================================================
objects_all            (N, K, 3) f32          every scene entity (LIBERO's object states: objects and
                                              fixtures) at the row (cm, world; NaN where absent; K = ``K_MAX``
                                              for every shard, padded)
objects_all_steps      (N, BLOCK, K, 3) f32   the same after each of the row's native steps (NaN past the end)
contact                (N, BLOCK, K) bool     the gripper touches entity k at that step (MuJoCo contacts)
contact_any            (N,) bool              the gripper touched a movable object during the row's block
moved_cm               (N,) f32               the largest movement of a movable object over the block (cm)
cmd                    (N,) i8                the command in progress at the row (0, 1, ...; -1 after the last)
ep_object_names        (E,) str               the K entities' names, ``|``-joined (``objects_all``' order)
ep_movable             (E,) str               the movable ones among them, ``|``-joined
ep_moves               (E, M, 4) f32          the commands: (dx, dy, dz) cm in the VLM's move frame, grip (< 0
                                              close, > 0 open, 0 keep), executed by the server's controller
ep_move_steps          (E, M) i32             native steps executed after each command (cumulative)
ep_controller          (E,) str               the controller (``trust``: Flex-π steered onto the command)
ep_group, ep_branch    (E,) i64 / i32         counterfactual group (same start state) and branch index
ep_branch_kind         (E,) str               expert | random | turn | grip (the first command's kind)
=====================  =====================  ==============================================================

    python scripts/flexpi_native.py --traces '<dir>/*.npz' --out <dir> --cameras vlmrl/flexpi/libero_cameras.json
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
from collections import defaultdict

import numpy as np

BLOCK, SIZE = 4, 128
K_MAX, M_MAX = 16, 4                     # entities and commands per trace (padded: shards concatenate)
BRANCH_KINDS = ("expert", "random", "turn", "random", "grip", "turn", "random", "random")   # flexpi_collect._branch_move
NATIVE_STEP = {"eef": np.float32, "eef_px": np.float32, "rot": np.float32, "fingers": np.float32, "objects": np.float32,
               "actions": np.float32, "success": bool, "t": np.int32}
NATIVE_EP_NUM = {"policy_ok": np.int8, "demo": np.int64, "start": np.int64, "noise": np.float32, "env_seed": np.int64}


def encode_jpeg(img: np.ndarray, quality: int = 95) -> bytes:
    from PIL import Image
    f = io.BytesIO()
    Image.fromarray(np.asarray(img, np.uint8)).save(f, format="JPEG", quality=quality)
    return f.getvalue()


def decode_jpeg(b: bytes) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(bytes(b))).convert("RGB"))


def upright128(stored: np.ndarray) -> np.ndarray:
    """A 256x256 frame as LIBERO datasets store it (the render rotated 180 degrees) -> the upright view, box-filtered
    to 128x128 (as ``vlmrl.wam.native.render_cameras`` renders)."""
    up = np.ascontiguousarray(stored[:, ::-1])
    k = up.shape[0] // SIZE
    return up.reshape(SIZE, k, SIZE, k, 3).mean((1, 3)).round().astype(np.uint8)


def eef_px(cam: dict, eef_m: np.ndarray) -> np.ndarray:
    """Hand positions (N, 3, m) -> (u, v) in [0, 1] of the upright agentview frame (u right, v down)."""
    from vlmrl.flexpi.command import project
    return (project(eef_m, cam["K"], cam["cam_to_world"]) / float(cam["size"])).astype(np.float32)


def physical(names: list[str], movable: set) -> list[int]:
    """The entities with a body of their own: LIBERO's objects and fixtures, not its regions and sites (a region of
    the table, ``main_table_*``; a fixture's sub-site, ``<fixture>_<part>``; anything ``*_region``)."""
    keep = []
    for k, n in enumerate(names):
        if n in movable:
            keep.append(k)
        elif not (n.startswith("main_table") or "_region" in n
                  or any(n != m and n.startswith(m + "_") for m in names)):
            keep.append(k)
    return keep


def convert(path: str, cams: dict, movable: set | None = None):
    """One recorded trace -> (per-row dict, per-episode dict), or None if it has no whole block."""
    with np.load(path, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    ft, act = np.asarray(z["frame_t"]), np.asarray(z["action"], np.float32)
    rows = [i for i, t in enumerate(ft) if t % BLOCK == 0 and t == BLOCK * i]          # the stride-4 frames, in order
    if len(rows) < 2:
        return None
    n = len(rows)
    suite = str(z["suite"])
    cam = cams[suite] if suite in cams else cams["_".join(suite.split("_")[:2])]
    st = np.asarray(z["state"], np.float64)[rows]
    all_names = [str(x) for x in z.get("scene_names", [])]
    K0 = len(all_names)
    pos0_all = np.asarray(z.get("scene_pos0", np.full((K0, 3), np.nan)), np.float32).reshape(K0, 3)
    pos_all = np.asarray(z.get("scene_pos", np.zeros((0, K0, 3))), np.float32).reshape(-1, K0, 3)
    con_all = np.asarray(z.get("contact", np.zeros((0, K0), bool)), bool).reshape(-1, K0)
    mov_names = {str(x) for x in z.get("movable_names", [])}
    keep = physical(all_names, mov_names)                  # objects and fixtures (regions are not bodies)
    names = [all_names[k] for k in keep]
    K = len(names)
    pos0, pos, con = pos0_all[keep], pos_all[:, keep], con_all[:, keep]
    goal_at = lambda t, g: (pos0_all if t == 0 else pos_all[t - 1])[g]   # the goal's target may be a region
    T = len(act)
    at_step = lambda t: pos0 if t == 0 else pos[t - 1]                      # entities after native step t
    goal = [str(x) for x in z.get("goal_names", [])] + ["", ""]
    gi = [all_names.index(g) if g in all_names else None for g in goal[:2]]
    if movable is None and mov_names:
        movable = mov_names                                                # LIBERO's objects (not its fixtures)
    mov = [k for k, nm in enumerate(names) if (movable is None or nm in movable)]
    if movable is None:                                                     # movable: the entities that ever moved
        span = np.nanmax(np.r_[pos0[None], pos], 0) - np.nanmin(np.r_[pos0[None], pos], 0) if K else np.zeros((0, 3))
        mov = [k for k in range(K) if np.nanmax(span[k]) > 0.002] if K else []
    r = {"agentview": [encode_jpeg(upright128(z["agentview"][i])) for i in rows],
         "wrist": [encode_jpeg(upright128(z["wrist"][i])) for i in rows],
         "eef": (st[:, :3] * 100).astype(np.float32), "eef_px": eef_px(cam, st[:, :3]),
         "rot": st[:, 3:6].astype(np.float32), "fingers": (st[:, 6:8] * 100).astype(np.float32),
         "t": (BLOCK * np.arange(n)).astype(np.int32)}
    r["actions"] = np.full((n, BLOCK, 7), np.nan, np.float32)
    r["objects_all"] = np.full((n, K, 3), np.nan, np.float32)
    r["objects_all_steps"] = np.full((n, BLOCK, K, 3), np.nan, np.float32)
    r["contact"] = np.zeros((n, BLOCK, K), bool)
    r["objects"] = np.full((n, 2, 3), np.nan, np.float32)
    succ = np.asarray(z.get("success", np.zeros(T, bool)), bool)
    r["success"] = np.array([bool(succ[t - 1]) if t > 0 else False for t in r["t"]])
    for j, t in enumerate(r["t"]):
        r["objects_all"][j] = at_step(int(t)) * 100
        for q, g in enumerate(gi):
            if g is not None:
                r["objects"][j, q] = goal_at(int(t), g) * 100
        for b in range(BLOCK):
            if t + b < T:
                r["actions"][j, b] = act[t + b]
                r["objects_all_steps"][j, b] = pos[t + b] * 100
                r["contact"][j, b] = con[t + b]
    r["actions"][-1] = np.nan                                               # the trace ends on its last row
    r["objects_all_steps"][-1], r["contact"][-1] = np.nan, False
    r["contact_any"] = r["contact"][:, :, mov].any((1, 2)) if mov else np.zeros(n, bool)
    if mov:
        ref = r["objects_all"][:, None, mov]
        steps = r["objects_all_steps"][:, :, mov]
        r["moved_cm"] = np.nan_to_num(np.linalg.norm(steps - ref, axis=-1)).max((1, 2)).astype(np.float32)
    else:
        r["moved_cm"] = np.zeros(n, np.float32)
    ms = np.asarray(z.get("move_steps", [T]), np.int64)
    r["cmd"] = np.array([int(np.searchsorted(ms, t, side="right")) if t < ms[-1] else -1 for t in r["t"]], np.int8)
    e = {"env_name": f"{suite}:{int(z['task_id'])}", "instruction": str(z["instruction"]),
         "kind": f"flexpi_{str(z.get('controller', 'trust'))}_branch" if str(z["kind"]) == "branch" else f"flexpi_{z['kind']}",
         "policy_ok": 0, "demo": int(z["demo"]), "start": int(z.get("t", 0)), "noise": -1.0, "env_seed": 0,
         "object_names": "|".join(names), "movable": "|".join(names[k] for k in mov),
         "moves": np.asarray(z.get("moves", np.zeros((0, 4))), np.float32), "move_steps": ms.astype(np.int32),
         "controller": str(z.get("controller", "")), "group": int(z.get("group", -1)), "branch": int(z.get("branch", -1)),
         "branch_kind": BRANCH_KINDS[int(z.get("branch", 0)) % len(BRANCH_KINDS)] if "branch" in z else ""}
    return r, e


def load_extras(shard: str) -> dict:
    """The extras of a native shard written here (``<shard>.extras``)."""
    with open(shard + ".extras", "rb") as f, np.load(f, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def save_shard(path: str, items: list, frame: np.ndarray):
    """Rows and episodes (``convert``'s) as one shard (the native keys of ``vlmrl/wam/native.py``) and its extras."""
    out, ext = {}, {}
    for cam in ("agentview", "wrist"):
        out[cam] = np.array([b for r, _ in items for b in r[cam]], dtype=bytes)
    for k, dt in NATIVE_STEP.items():
        out[k] = np.concatenate([r[k] for r, _ in items]).astype(dt)
    out["episode"] = np.concatenate([np.full(len(r["t"]), i, np.int32) for i, (r, _) in enumerate(items)])
    K = K_MAX
    assert all(r["objects_all"].shape[1] <= K for r, _ in items), "more scene entities than K_MAX"
    pad = lambda x, axis: np.concatenate([x, np.full(x.shape[:axis] + (K - x.shape[axis],) + x.shape[axis + 1:],
                                                     np.nan if x.dtype != bool else False, x.dtype)], axis)
    ext["objects_all"] = np.concatenate([pad(r["objects_all"], 1) for r, _ in items])
    ext["objects_all_steps"] = np.concatenate([pad(r["objects_all_steps"], 2) for r, _ in items])
    ext["contact"] = np.concatenate([pad(r["contact"], 2) for r, _ in items])
    for k in ("contact_any", "moved_cm", "cmd"):
        ext[k] = np.concatenate([r[k] for r, _ in items])
    for k in ("env_name", "instruction", "kind"):
        out["ep_" + k] = np.array([e[k] for _, e in items])
    for k in ("object_names", "movable", "controller", "branch_kind"):
        ext["ep_" + k] = np.array([e[k] for _, e in items])
    for k, dt in NATIVE_EP_NUM.items():
        out["ep_" + k] = np.array([e[k] for _, e in items], dtype=dt)
    assert all(len(e["moves"]) <= M_MAX for _, e in items)
    ext["ep_moves"] = np.stack([np.r_[e["moves"].reshape(-1, 4), np.full((M_MAX - len(e["moves"]), 4), np.nan,
                                                                        np.float32)] for _, e in items])
    ext["ep_move_steps"] = np.stack([np.r_[e["move_steps"], np.full(M_MAX - len(e["move_steps"]), -1, np.int32)]
                                     for _, e in items])
    ext["ep_group"] = np.array([e["group"] for _, e in items], np.int64)
    ext["ep_branch"] = np.array([e["branch"] for _, e in items], np.int32)
    out["frame"] = np.asarray(frame, np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **out)
    with open(path + ".extras.tmp", "wb") as f:
        np.savez_compressed(f, **ext)
    os.replace(path + ".extras.tmp", path + ".extras")
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traces", required=True, help="comma-separated globs of flexpi_collect.py files")
    p.add_argument("--out", required=True)
    p.add_argument("--cameras", required=True, help="scripts/flexpi_cameras.py's JSON")
    p.add_argument("--per-shard", type=int, default=256)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    from concurrent.futures import ProcessPoolExecutor

    from vlmrl.flexpi.cond import load_cameras
    from vlmrl.flexpi.server import VLM_TO_WORLD
    cams = load_cameras(a.cameras)
    paths = sorted(q for g in a.traces.split(",") for q in glob.glob(g.strip()))
    by_task = defaultdict(list)
    dirs = {d: i for i, d in enumerate(sorted({os.path.dirname(os.path.abspath(q)) for q in paths}))}
    with ProcessPoolExecutor(a.workers) as ex:
        for path, res in zip(paths, ex.map(_convert_one, paths, [a.cameras] * len(paths), chunksize=16)):
            if res is not None:                  # groups are numbered per collection directory: made unique
                res[1]["group"] = dirs[os.path.dirname(os.path.abspath(path))] * 1_000_000 + res[1]["group"]
                by_task[res[1]["env_name"]].append(res)
    sizes = defaultdict(int)                     # whole counterfactual groups only: every state keeps all its branches
    for items in by_task.values():
        for _, e in items:
            sizes[e["group"]] += 1
    full = max(set(sizes.values()), key=list(sizes.values()).count) if sizes else 0
    dropped = 0
    for task in list(by_task):
        keep = [it for it in by_task[task] if it[1]["group"] < 0 or sizes[it[1]["group"]] >= full]
        dropped += len(by_task[task]) - len(keep)
        by_task[task] = keep
    summary = {"traces_in": len(paths), "traces_out": 0, "rows": 0, "shards": 0, "contact_rows": 0, "moved_rows": 0,
               "group_size": full, "dropped_incomplete": dropped, "states": sum(1 for g, n in sizes.items() if n >= full),
               "per_task": {}}
    for task, items in sorted(by_task.items()):
        suite, tid = task.split(":")
        for s in range(0, len(items), a.per_shard):
            part = items[s:s + a.per_shard]
            save_shard(os.path.join(a.out, f"{suite}_{int(tid):02d}_{s // a.per_shard:03d}.npz"), part, VLM_TO_WORLD)
            summary["shards"] += 1
        rows = sum(len(r["t"]) for r, _ in items)
        summary["traces_out"] += len(items)
        summary["rows"] += rows
        summary["contact_rows"] += int(sum(r["contact_any"].sum() for r, _ in items))
        summary["moved_rows"] += int(sum((r["moved_cm"] > 0.5).sum() for r, _ in items))
        summary["per_task"][task] = {"traces": len(items), "rows": rows,
                                     "success": float(np.mean([r["success"].any() for r, _ in items]))}
    summary["contact_frac"] = summary["contact_rows"] / max(summary["rows"], 1)
    summary["moved_frac"] = summary["moved_rows"] / max(summary["rows"], 1)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_task"}), flush=True)


_CAMS: dict = {}


def _convert_one(path, cameras):
    from vlmrl.flexpi.cond import load_cameras
    if cameras not in _CAMS:
        _CAMS[cameras] = load_cameras(cameras)
    try:
        return convert(path, _CAMS[cameras])
    except Exception as e:                       # a damaged trace is skipped, not the collection
        print(f"skip {path}: {e!r}", flush=True)
        return None


if __name__ == "__main__":
    main()
