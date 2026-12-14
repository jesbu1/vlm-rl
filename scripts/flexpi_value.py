"""A value head for one-step offline VLM-RL on LIBERO: how close an observation is to finishing its task, from frozen
DINOv3 features (Flex-π's encoder, ``vlmrl.flexpi.wam.ImaginedLibero.dino``). The long-horizon term of the one-move
reward: a move's immediate progress alone does not pay for closing the gripper.

Targets ``gamma ** (steps to success / 20)`` (a move is about 20 steps): the training tasks' demonstration states of
``scripts/flexpi_starts.py`` (demonstrations ``--demos``; every one succeeds at its end), and the episodes of
``scripts/flexpi_collect.py`` that succeeded (every 20th step) or that failed after perturbed or exploratory moves
(target 0; the failed demonstration-waypoint and Flex-π episodes are left out, their states look like the
demonstrations'). Patch features are reduced by a fixed random projection (``--proj`` dims); the head is a per-patch
MLP, mean- and max-pooled, with the pooled feature. Writes the head (``--out``), loaded by ``vlmrl.flexpi.wam`` as the
``value`` score.

    python scripts/flexpi_value.py $FP --starts data/libero_starts --episodes data/wm_episodes --out value.pt
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import torch
import torch.nn as nn

STEP = 20                  # steps per move, the value's time unit


class ValueHead(nn.Module):
    def __init__(self, dim: int, proj: int = 128, hidden: int = 256, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("R", torch.randn(dim, proj, generator=g) / proj ** 0.5)
        self.patch = nn.Sequential(nn.Linear(proj, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.pooled = nn.Linear(dim, hidden)
        self.out = nn.Sequential(nn.GELU(), nn.Linear(3 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def reduce(self, f: torch.Tensor):
        """Unit patch features [B, P, D] -> (projected patches [B, P, proj], pooled [B, D])."""
        return f @ self.R, nn.functional.normalize(f.mean(1), dim=-1)

    def forward_reduced(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        h = self.patch(p)
        return torch.sigmoid(self.out(torch.cat([h.mean(1), h.amax(1), self.pooled(q)], -1))[:, 0])

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.forward_reduced(*self.reduce(f.float()))


def load(path: str, device="cuda") -> ValueHead:
    ck = torch.load(path, map_location="cpu")
    h = ValueHead(**ck["config"])
    h.load_state_dict(ck["state"])
    return h.to(device).eval()


def samples(a) -> list[tuple]:
    """(observation getter, target, split) over the demonstration states and the collected episodes."""
    from vlmrl.flexpi.wam import obs_of
    lo, _, hi = a.demos.partition("-")
    train_demos = range(int(lo), int(hi) + 1)
    out = []
    index = json.load(open(os.path.join(a.starts, "index.json")))["tasks"]
    for task in sorted(index):
        with np.load(os.path.join(a.starts, task.replace(":", "_") + ".npz")) as d:
            d = {k: d[k] for k in d.files}
        for i in range(len(d["t"])):
            split = "train" if int(d["demo"][i]) in train_demos else "val"
            out.append((lambda d=d, i=i: obs_of(d, i), a.gamma ** (d["to_end"][i] / STEP), split, "demo"))
            out.append((lambda d=d, i=i: obs_of(d, i, "ref_"), a.gamma ** (d["ref_to_end"][i] / STEP), split, "demo"))
        for k in range(len(d["final_state"])):
            split = "train" if k in train_demos else "val"
            out.append((lambda d=d, k=k: obs_of(d, k, "final_"), 1.0, split, "demo"))
    paths = sorted(glob.glob(os.path.join(a.episodes, "*.npz")))
    for j, p in enumerate(paths):
        with np.load(p) as e:
            kind, succ, ft = str(e["kind"]), e["success"], e["frame_t"]
            hit = int(np.argmax(succ)) if succ.any() else None
            if hit is None and kind not in ("dart", "explore"):
                continue
            split = "val" if j % 10 == 0 else "train"
            for f in range(0, len(ft), STEP // 4):
                t = int(ft[f])
                v = 0.0 if hit is None else a.gamma ** (max(hit - t, 0) / STEP)
                out.append((lambda p=p, f=f: _episode_obs(p, f), v, split, "success" if hit is not None else "failed"))
    return out


_cache: dict = {}


def _episode_obs(path, f):
    if path not in _cache:
        if len(_cache) > 8:
            _cache.pop(next(iter(_cache)))
        with np.load(path) as e:
            _cache[path] = {k: e[k] for k in ("agentview", "wrist", "depth_agentview", "depth_wrist", "state")}
    e = _cache[path]
    return {"agent": e["agentview"][f], "wrist": e["wrist"][f], "depth_a": e["depth_agentview"][f],
            "depth_w": e["depth_wrist"][f], "state": e["state"][f]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--intrinsics", required=True)
    p.add_argument("--starts", required=True)
    p.add_argument("--episodes", required=True, help="scripts/flexpi_collect.py's episodes")
    p.add_argument("--demos", default="0-44", help="demonstrations for training (the others validate)")
    p.add_argument("--gamma", type=float, default=0.9, help="per move (20 steps)")
    p.add_argument("--proj", type=int, default=128)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from vlmrl.flexpi.runtime import FlexPi
    from vlmrl.flexpi.wam import ImaginedLibero
    fp = FlexPi(a.repo, a.ckpt, intrinsics=a.intrinsics)
    w = ImaginedLibero(fp, a.starts)
    data = samples(a)
    print(f"{len(data)} samples: " + ", ".join(f"{k} {sum(x[3] == k for x in data)}" for k in ("demo", "success",
                                                                                              "failed")), flush=True)
    head = None
    P, Q = [], []
    for b in range(0, len(data), 32):
        f = w.dino([g() for g, *_ in data[b:b + 32]])
        if head is None:
            head = ValueHead(f.shape[-1], a.proj).to(fp.device)
        with torch.no_grad():
            p_, q_ = head.reduce(f)
        P.append(p_.half().cpu())
        Q.append(q_.half().cpu())
        if b % 3200 == 0:
            print(f"features {b}/{len(data)}", flush=True)
    P, Q = torch.cat(P), torch.cat(Q)
    y = torch.tensor([x[1] for x in data], dtype=torch.float32)
    tr = torch.tensor([x[2] == "train" for x in data])
    opt = torch.optim.AdamW([q for n, q in head.named_parameters() if n != "R"], lr=1e-3, weight_decay=1e-4)
    idx = torch.nonzero(tr)[:, 0]

    def evaluate(mask):
        head.eval()
        with torch.no_grad():
            pr = torch.cat([head.forward_reduced(P[i:i + 512].float().to(fp.device), Q[i:i + 512].float().to(fp.device))
                            .cpu() for i in range(0, len(P), 512)])
        head.train()
        pr, t = pr[mask], y[mask]
        kinds = np.array([x[3] for x in data])[mask.numpy()]
        out = {"mse": float(((pr - t) ** 2).mean()), "corr": float(np.corrcoef(pr, t)[0, 1])}
        dm = kinds == "demo"
        if dm.any():
            out["demo_corr"] = float(np.corrcoef(pr[dm], t[dm])[0, 1])
        s, f = pr[kinds == "success"], pr[kinds == "failed"]
        if len(s) and len(f):
            out["success_vs_failed_auc"] = float((s[:, None] > f[None, :]).float().mean())
        return out

    for ep in range(a.epochs):
        perm = idx[torch.randperm(len(idx))]
        for i in range(0, len(perm), 256):
            j = perm[i:i + 256]
            pr = head.forward_reduced(P[j].float().to(fp.device), Q[j].float().to(fp.device))
            loss = ((pr - y[j].to(fp.device)) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep % 5 == 4 or ep == a.epochs - 1:
            print(f"epoch {ep + 1}: train {evaluate(tr)} val {evaluate(~tr)}", flush=True)
    torch.save({"config": {"dim": int(Q.shape[1]), "proj": a.proj}, "state": head.state_dict(), "gamma": a.gamma,
                "step": STEP, "val": evaluate(~tr)}, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
