"""Imagine, then act (``vlmrl.flexpi.imagine``) on counterfactual branches: does Flex-π's action expert read the
future it is shown, and can a command be put into the imagined future?

Runs in Flex-π's environment with this repo on PYTHONPATH. Data: ``scripts/flexpi_collect.py --branch`` groups (the
same recorded state followed by K different moves; frames every 4 steps). The first 32 steps of each branch from the
shared first frame are the window; its real outcome is the branch's frames and hand path.

* ``idm``: the action expert acting on each branch's *real* future (VAE / DINOv3 / pointmap latents of the recorded
  frames) held at noise level ``--levels`` (1 = no future: the policy's prior). The acted chunk's hand displacement
  (``GAIN``) against its own branch's real displacement and the other branches' (own closer: an inverse-dynamics
  model; chance otherwise).
* ``steer``: for each branch, the future imagined toward its real displacement (classifier guidance, ``--scales``;
  0 = unguided), then acted on. The imagined frames against every branch's real frames (PSNR, own vs the others), the
  hand readout of the imagined last frame (``--readout``, ``scripts/flexpi_imagine_probe.py train-readout``) against
  every branch's real end, and the acted chunk's displacement against the command.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import time

import numpy as np
import torch

from vlmrl.flexpi.steer import GAIN


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def groups(paths, every: int = 1, first: int = 0, limit: int | None = None) -> list[list[str]]:
    """Branch files grouped by start state (their ``group``), every ``every``-th group from the ``first``."""
    by = {}
    for p in sorted(paths):
        with np.load(p) as d:
            by.setdefault(int(d["group"]), []).append(p)
    keys = sorted(by)[first::every]
    return [by[k] for k in keys[:limit]]


def psnr(x, y):
    m = np.mean((x.astype(np.float32) - y.astype(np.float32)) ** 2)
    return float(10 * np.log10(255.0 ** 2 / max(m, 1e-6)))


class Group:
    """One start state's branches: anchors, real futures (latents and composites), executed and real displacements."""

    def __init__(self, fp, W, paths, horizon: int):
        from vlmrl.flexpi.imagine import future_from_sample
        idx = [k for k, (i, f) in enumerate(W.index) if f == 0 and W.paths[i] in paths]
        self.n = len(idx)
        anc, futs = [], []
        for k in idx:
            a, f = future_from_sample(fp, W.sample(k))
            anc.append(a)
            futs.append(f)
        self.anc = {k: torch.cat([a[k] for a in anc]) for k in anc[0]}
        self.fut = {k: torch.cat([f[k] for f in futs]) for k in futs[0]}
        self.disp_exec, self.disp_real, self.end, self.frames, self.meta = [], [], [], [], []
        T = horizon // 4
        for k in idx:
            i, _ = W.index[k]
            d = W._episode(i)
            self.disp_exec.append((d["action"][:horizon, :3].astype(np.float64) * GAIN).sum(0))
            self.disp_real.append(d["state"][T, :3] - d["state"][0, :3])
            self.end.append(d["state"][T, :3].astype(np.float64))
            self.frames.append(np.stack([composite(fp, fp.inputs_from_frames(d["agentview"][j], d["wrist"][j], d["state"][j],
                                                                            d["depth_agentview"][j], d["depth_wrist"][j]))
                                         for j in range(T + 1)]))
            self.meta.append({"file": os.path.basename(W.paths[i]), "suite": str(d["suite"]), "task": int(d["task_id"]),
                              "branch": int(d["branch"])})
        self.disp_exec, self.disp_real, self.end = map(np.stack, (self.disp_exec, self.disp_real, self.end))


def composite(fp, inp) -> np.ndarray:
    x = inp["image"][0].float().clamp(-1, 1)
    return ((x + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()


def own_closer(pred: np.ndarray, truth: np.ndarray) -> list[float]:
    """For each row j: the share of other rows k whose truth is farther from pred[j] than truth[j] is."""
    out = []
    for j in range(len(pred)):
        own = np.linalg.norm(pred[j] - truth[j])
        oth = [np.linalg.norm(pred[j] - truth[k]) for k in range(len(pred)) if k != j]
        out.append(float(np.mean([own < o for o in oth])) if oth else float("nan"))
    return out


def _setup(a):
    from vlmrl.flexpi.runtime import FlexPi
    fp = FlexPi(a.repo, a.ckpt, intrinsics=a.intrinsics, seed=a.seed, adapter=a.adapter)
    gs = groups(glob.glob(os.path.join(a.data, "*.npz")), every=a.every, first=a.first, limit=a.groups)
    W = _load_script("flexpi_wm_train").Windows(fp, [p for g in gs for p in g])
    return fp, W, gs


def _write(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def cmd_idm(a):
    from vlmrl.flexpi.imagine import act
    fp, W, gs = _setup(a)
    for gi, paths in enumerate(gs):
        g = Group(fp, W, paths, fp.horizon)
        for s in a.levels:
            gen = torch.Generator().manual_seed(a.seed + gi)
            ch = act(fp, g.anc, g.fut, s_vis=s, gen=gen)
            disp = (ch[:, :, :3].astype(np.float64) * GAIN).sum(1)
            oc = own_closer(disp, g.disp_real)
            for j in range(g.n):
                rec = {**g.meta[j], "group": gi, "level": s, "own_closer": oc[j],
                       "err_cm": 100 * float(np.linalg.norm(disp[j] - g.disp_real[j])),
                       "err_exec_cm": 100 * float(np.linalg.norm(disp[j] - g.disp_exec[j])),
                       "cos": float(disp[j] @ g.disp_real[j] / (np.linalg.norm(disp[j]) * np.linalg.norm(g.disp_real[j]) + 1e-9)),
                       "real_cm": 100 * float(np.linalg.norm(g.disp_real[j])), "pred": disp[j].tolist(),
                       "real": g.disp_real[j].tolist(), "grip": float(ch[j, :, 6].mean())}
                _write(a.out, rec)
        print(f"group {gi + 1}/{len(gs)} done", flush=True)
    summarize(a.out, "level")


def cmd_steer(a):
    from vlmrl.flexpi.imagine import act, imagine, Guide
    from vlmrl.flexpi.runtime import split_views
    fp, W, gs = _setup(a)
    readout = None
    if a.readout:
        readout = _load_script("flexpi_imagine_probe").Readout().cuda().eval()
        readout.load_state_dict(torch.load(a.readout, map_location="cuda"))
    ro = lambda fr: readout(torch.as_tensor(fr).cuda()).detach().cpu().numpy().astype(np.float64)
    for gi, paths in enumerate(gs):
        g = Group(fp, W, paths, fp.horizon)
        n = np.full(g.n, fp.horizon)
        real_ro = ro(np.stack([f[-1] for f in g.frames])) if readout is not None else None
        for sc in a.scales:
            t0 = time.time()
            gen = torch.Generator().manual_seed(a.seed + gi)              # the same noise for every scale
            log = []
            guide = None if sc == 0 else Guide(disp=g.disp_real, n=n, scale=sc, iters=a.iters, until=a.until)
            with torch.no_grad() if guide is None else torch.enable_grad():
                x = imagine(fp, g.anc, steps=a.steps, guide=guide, gen=gen, log=log)
            ch = act(fp, g.anc, x, 0.0, gen=gen)
            frames = fp.decode(x["v"])
            sec = time.time() - t0
            disp = (ch[:, :, :3].astype(np.float64) * GAIN).sum(1)
            T = min(frames.shape[1], g.frames[0].shape[0])
            ps = {view: np.array([[np.mean([psnr(split_views(frames[j, t])[view], split_views(g.frames[k][t])[view])
                                            for t in range(1, T)]) for k in range(g.n)] for j in range(g.n)])
                  for view in ("agentview", "wrist")}
            hand = ro(frames[:, -1]) if readout is not None else None
            oc_act = own_closer(disp, g.disp_real)
            oc_hand = own_closer(hand, g.end) if hand is not None else [None] * g.n
            for j in range(g.n):
                others = [k for k in range(g.n) if k != j]
                rec = {**g.meta[j], "group": gi, "scale": sc, "sec": sec / g.n,
                       "act_err_cm": 100 * float(np.linalg.norm(disp[j] - g.disp_real[j])), "act_own_closer": oc_act[j],
                       "hand_own_closer": oc_hand[j], "real_cm": 100 * float(np.linalg.norm(g.disp_real[j])),
                       "guide_err_cm_first": 100 * float(log[0][j]) if log else None,
                       "guide_err_cm_last": 100 * float(log[-1][j]) if log else None}
                for view in ps:
                    rec[f"psnr_{view}_own"] = float(ps[view][j, j])
                    rec[f"psnr_{view}_other"] = float(ps[view][j, others].mean())
                    rec[f"psnr_{view}_own_best"] = float(ps[view][j, j] > ps[view][j, others].max())
                if hand is not None:
                    rec["hand_err_cm"] = 100 * float(np.linalg.norm(hand[j] - g.end[j]))
                    rec["hand_disp_err_cm"] = 100 * float(np.linalg.norm((hand[j] - real_ro[j]) - (g.end[j] - real_ro[j])))
                    rec["readout_real_err_cm"] = 100 * float(np.linalg.norm(real_ro[j] - g.end[j]))
                _write(a.out, rec)
            if a.save_frames and gi < a.save_frames:
                np.savez_compressed(os.path.splitext(a.out)[0] + f"_g{gi}_s{sc}.npz", imagined=frames,
                                    real=np.stack(g.frames), disp_real=g.disp_real)
        print(f"group {gi + 1}/{len(gs)} done", flush=True)
    summarize(a.out, "scale")


def summarize(path, by: str):
    rows = [json.loads(l) for l in open(path)]
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float)) and k not in ("group", "task", "branch", by)]
    for v in sorted({r[by] for r in rows}):
        rs = [r for r in rows if r[by] == v]
        stats = []
        for k in keys:
            xs = [r[k] for r in rs if isinstance(r.get(k), (int, float)) and np.isfinite(r[k])]
            if xs:
                stats.append(f"{k} {np.median(xs) if k.endswith('_cm') else np.mean(xs):.3f}")
        print(f"{by}={v} n={len(rs)} " + " ".join(stats), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("idm", "steer"):
        s = sub.add_parser(name)
        s.add_argument("--repo", required=True)
        s.add_argument("--ckpt", required=True)
        s.add_argument("--intrinsics", required=True)
        s.add_argument("--adapter", default=None)
        s.add_argument("--data", required=True, help="a directory of flexpi_collect.py --branch files")
        s.add_argument("--groups", type=int, default=20)
        s.add_argument("--every", type=int, default=1)
        s.add_argument("--first", type=int, default=0)
        s.add_argument("--seed", type=int, default=0)
        s.add_argument("--out", required=True)
    sub.choices["idm"].add_argument("--levels", type=float, nargs="+", default=[0.0, 0.3, 0.6, 0.9, 1.0])
    q = sub.choices["steer"]
    q.add_argument("--scales", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2])
    q.add_argument("--iters", type=int, default=1)
    q.add_argument("--steps", type=int, default=8)
    q.add_argument("--until", type=float, default=0.0)
    q.add_argument("--readout", default=None)
    q.add_argument("--save-frames", type=int, default=0, help="save the imagined and real frames of this many groups")
    s = sub.add_parser("summarize")
    s.add_argument("path")
    s.add_argument("--by", default="level")
    a = p.parse_args()
    if a.cmd == "summarize":
        return summarize(a.path, a.by)
    {"idm": cmd_idm, "steer": cmd_steer}[a.cmd](a)


if __name__ == "__main__":
    main()
