"""Advantage quantiles of every recorded chunk, from a native-chunk WAM's own value head (pi1-style advantage
conditioning; ``WAMTrainConfig.adv_tag``).

The WAM's world mode predicts the value (gamma ** chunks to success) of the observation a chunk leads to, given the
chunk: v_i for transition i. The value of the observation a chunk starts from is the previous transition's
prediction, so a chunk's advantage is A_i = v_i - v_prev / gamma (0 for a chunk that keeps the value on schedule,
negative for one that loses ground); the first chunk of a trace has no previous one (q = 0.5). Quantiles are per
task: q_i in [0, 1]. Written per shard next to it (``<shard>.adv-<tag>.npy``: one q per row, NaN where a row starts
no chunk), with the mean q per trace kind printed as the sanity check (demonstrations should sit above perturbed
chunks).

    python scripts/wam_advantage.py --wam runs/libero_native/big_h16/wam.pt --tag q1 \\
        --data 'data/libero_native/demos/*.npz,data/libero_native/flexpi/*.npz,...'
"""
from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wam", required=True)
    p.add_argument("--data", required=True, help="comma-separated globs of native shards")
    p.add_argument("--tag", required=True)
    p.add_argument("--steps", type=int, default=4, help="the world mode's denoising steps")
    p.add_argument("--batch", type=int, default=512)
    a = p.parse_args()
    from vlmrl.wam.data import EpisodeData
    from vlmrl.wam.model import WAMConfig, WAMDiT, alpha_bars, sample
    from vlmrl.wam.train import ChunkTransitions, WAMTrainConfig, _to_np, prepare_latents, side_path, load_vae
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.wam, map_location="cpu", weights_only=False)
    paths = [f for g in a.data.split(",") for f in sorted(glob.glob(os.path.expanduser(g.strip())))
             if f.endswith(".npz") and not f.endswith(".tmp.npz")]
    tc = {k: v for k, v in ck["train_cfg"].items() if k in {f.name for f in dataclasses.fields(WAMTrainConfig)}}
    cfg = WAMTrainConfig(**{**tc, "data": paths, "latents_on_cpu": True, "unsteered_kinds": None})
    vae, tag = load_vae(ck, dev)
    prepare_latents(paths, vae, tag, dev, cameras=list(cfg.cameras))
    data = EpisodeData.load(paths, images=False, latents=tag, cameras=list(cfg.cameras))
    mcfg = WAMConfig(**ck["model_cfg"])
    model = WAMDiT(mcfg).to(dev).eval().requires_grad_(False)
    model.load_state_dict(ck["model"], strict=False)
    tr = ChunkTransitions(data, mcfg, cfg, _to_np(ck["stats"]), ck["text_table"], dev)
    ab = alpha_bars(mcfg, dev)
    v = np.zeros(len(tr), np.float32)
    g = torch.Generator(device=dev).manual_seed(0)
    for i in range(0, len(tr), a.batch):
        idx = torch.arange(i, min(i + a.batch, len(tr)), device=dev)
        b = tr.batch(idx, generator=g)
        _, _, logit, _ = sample(model, ab, a.steps, "world", b["text"], b["history"], b["past"], b["state"],
                                action=b["act"], generator=g)
        v[i:i + len(idx)] = torch.sigmoid(logit[:, 1].float()).cpu().numpy()
    R = cfg.chunk // 4
    rows, ep = tr.rows, data.steps["episode"]
    at = {int(r): k for k, r in enumerate(rows)}
    gamma = cfg.value_gamma
    adv = np.full(len(rows), np.nan, np.float32)
    for k, r in enumerate(rows):
        j = at.get(int(r) - R)
        if j is not None and ep[rows[j]] == ep[r]:
            adv[k] = v[k] - v[j] / gamma
    names = np.asarray(data.eps["env_name"])[ep[rows]]
    q = np.full(len(rows), 0.5, np.float32)
    for name in np.unique(names):
        m = (names == name) & np.isfinite(adv)
        if m.sum() > 1:
            order = adv[m].argsort().argsort()
            q[np.nonzero(m)[0]] = order / (m.sum() - 1)
    per_row = np.full(len(ep), np.nan, np.float32)
    per_row[rows] = q
    start = 0
    for f in paths:
        with np.load(f, allow_pickle=False) as d:
            n = len(d["episode"])
        np.save(side_path(f, "adv", a.tag), per_row[start:start + n])
        start += n
    kinds = np.asarray(data.eps["kind"])[ep[rows]]
    stats = {str(k): {"chunks": int((kinds == k).sum()), "mean_q": round(float(q[kinds == k].mean()), 3),
                      "mean_adv": round(float(np.nanmean(adv[kinds == k])), 4), "mean_v": round(float(v[kinds == k].mean()), 3)}
             for k in np.unique(kinds)}
    print(json.dumps({"transitions": len(rows), "with_previous": int(np.isfinite(adv).sum()), "by_kind": stats}, indent=1))


if __name__ == "__main__":
    main()
