"""Check converted native shards (``scripts/flexpi_native.py``): counts, contact and movement fractions, and a decoded
sample (both cameras of a few rows of one trace, the hand's recorded projection marked on the agentview) as a PNG.

    python scripts/flexpi_native_check.py --shards '<dir>/*.npz' --png sample.png --out check.json
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards", required=True)
    p.add_argument("--png", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    spec = importlib.util.spec_from_file_location("fn", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                     "flexpi_native.py"))
    fn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fn)
    shards = sorted(q for q in glob.glob(a.shards) if not q.endswith(".tmp.npz"))
    rep = {"shards": len(shards), "traces": 0, "rows": 0, "native_steps": 0, "bytes": 0, "contact_rows": 0,
           "moved_rows": 0, "contact_traces": 0, "moved_traces": 0, "success_traces": 0, "tasks": {}, "kinds": {},
           "finite_actions_rows": 0, "eef_px_in_frame": 0}
    for s in shards:
        rep["bytes"] += os.path.getsize(s) + os.path.getsize(s + ".extras")
        with np.load(s) as d:
            ep, act, px, succ = d["episode"], d["actions"], d["eef_px"], d["success"]
            names, kinds = d["ep_env_name"], d["ep_kind"]
        x = fn.load_extras(s)
        E = len(names)
        rep["traces"] += E
        rep["rows"] += len(ep)
        rep["finite_actions_rows"] += int(np.isfinite(act).all((1, 2)).sum())
        rep["native_steps"] += int(np.isfinite(act).all((1, 2)).sum()) * act.shape[1]
        rep["eef_px_in_frame"] += int(((px >= 0) & (px <= 1)).all(1).sum())
        rep["contact_rows"] += int(x["contact_any"].sum())
        rep["moved_rows"] += int((x["moved_cm"] > 0.5).sum())
        for e in range(E):
            m = ep == e
            rep["contact_traces"] += int(x["contact_any"][m].any())
            rep["moved_traces"] += int((x["moved_cm"][m] > 1.0).any())
            rep["success_traces"] += int(succ[m].any())
        for n_ in names:
            rep["tasks"][str(n_)] = rep["tasks"].get(str(n_), 0) + 1
        for k_ in x["ep_branch_kind"]:
            rep["kinds"][str(k_)] = rep["kinds"].get(str(k_), 0) + 1
    for k in ("contact", "moved"):
        rep[f"{k}_frac_rows"] = rep[f"{k}_rows"] / max(rep["rows"], 1)
        rep[f"{k}_frac_traces"] = rep[f"{k}_traces"] / max(rep["traces"], 1)
    rep["success_frac_traces"] = rep["success_traces"] / max(rep["traces"], 1)
    rep["gb"] = rep["bytes"] / 1e9
    if shards:                                    # a decoded sample: the trace with the most contact in the first shard
        from PIL import Image, ImageDraw
        with np.load(shards[0]) as d:
            ep, av, wr, px = d["episode"], d["agentview"], d["wrist"], d["eef_px"]
        x = fn.load_extras(shards[0])
        e = int(np.argmax(np.bincount(ep, weights=x["contact_any"].astype(float))))
        rows = np.nonzero(ep == e)[0][::max(1, (ep == e).sum() // 6)][:6]
        tiles = []
        for i in rows:
            ag = Image.fromarray(fn.decode_jpeg(av[i]))
            dr = ImageDraw.Draw(ag)
            u, v = px[i] * 128
            dr.ellipse([u - 3, v - 3, u + 3, v + 3], outline=(255, 0, 0))
            tiles.append(np.concatenate([np.asarray(ag), fn.decode_jpeg(wr[i])], 0))
        Image.fromarray(np.concatenate(tiles, 1)).save(a.png)
        rep["sample"] = {"shard": os.path.basename(shards[0]), "episode": e, "rows": [int(r) for r in rows],
                         "contact": [bool(x["contact_any"][r]) for r in rows]}
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("tasks",)}), flush=True)


if __name__ == "__main__":
    main()
