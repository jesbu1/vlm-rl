"""Evaluation of a WAM: as a policy in the real simulator (closed loop) and as a world model on held-out episodes.

    closed_loop(wam, "MT10", "train", episodes_per_task=50)     # per-task success through MetaWorldVecEnv
    frame_prediction(wam, data, horizons=(1, 3, 5))              # open-loop, true actions: MSE / PSNR by horizon
    save_strips(wam, data, episodes, "strip.png")                # real vs imagined frames, whole episodes
"""
from __future__ import annotations

import time
from typing import Sequence

import numpy as np
import torch

from vlmrl.wam.adapter import MetaWorldWAM, obs_fields
from vlmrl.wam.data import EpisodeData, benchmark_variations, clip_move
from vlmrl.wam.train import PAD_ACTION


def closed_loop(wam: MetaWorldWAM | None, bench_name: str, split: str, tasks: Sequence[str] | None = None,
                episodes_per_task: int = 50, max_turns: int = 15, bench_seed: int = 0, **env_kw) -> dict:
    """The WAM's policy (``predict_action``) drives the real ``MetaWorldVecEnv(action_frame="camera")``; the WAM state
    is advanced with the real observations (``observe``). Variations 0 .. episodes_per_task - 1 of every task (more
    episodes than variations: they repeat; resets are deterministic, the policy samples). ``wam=None``: the scripted
    expert (``oracle_action``) on the same episodes, the reference. Returns per-task success rates and turns."""
    from vlmrl.envs.metaworld import MetaWorldVecEnv, oracle_action
    from vlmrl.wam.adapter import start_states_from_env
    by_task: dict[str, list[dict]] = {}
    for s, _ in benchmark_variations(bench_name, split, tasks, bench_seed):
        by_task.setdefault(s["env_name"], []).append(s)
    env = MetaWorldVecEnv(bench_name, seed=bench_seed, action_frame="camera", **env_kw)
    res, t0 = {}, time.time()
    try:
        for name, vs in sorted(by_task.items()):
            starts = [dict(vs[i % len(vs)], seed=i) for i in range(episodes_per_task)]
            filled = start_states_from_env(env, starts)
            states = wam.init(filled) if wam is not None else [None] * len(starts)
            active, ok, turns = list(range(len(starts))), np.zeros(len(starts), bool), np.zeros(len(starts), int)
            for t in range(max_turns):
                if not active:
                    break
                if wam is None:
                    a = np.stack([oracle_action(env, k) for k in active])
                else:
                    a = wam.predict_action([states[k] for k in active])
                results = env.step(active, list(a))
                new = (wam.observe([states[k] for k in active], a, [r.obs for r in results]) if wam is not None
                       else [None] * len(active))
                still = []
                for j, (k, r) in enumerate(zip(active, results)):
                    states[k] = new[j]
                    turns[k] = t + 1
                    if r.info.get("success"):
                        ok[k] = True
                    elif not (r.terminated or r.truncated):
                        still.append(k)
                active = still
            res[name] = {"success": float(ok.mean()), "episodes": len(starts),
                         "turns_success": float(turns[ok].mean()) if ok.any() else None}
            print(f"{bench_name}/{split} {name}: {ok.mean():.2f} ({len(starts)} ep, {time.time() - t0:.0f}s)", flush=True)
    finally:
        env.close()
    return {"bench": bench_name, "split": split, "tasks": res,
            "mean": float(np.mean([r["success"] for r in res.values()])) if res else float("nan")}


def _psnr(mse):
    return 10 * np.log10(1.0 / np.maximum(mse, 1e-10))


@torch.no_grad()
def frame_prediction(wam: MetaWorldWAM, data: EpisodeData, horizons: Sequence[int] = (1, 3, 5),
                     max_windows: int | None = 4000, seed: int = 0) -> dict:
    """Open-loop prediction from real observations at t0 (history t0-1, t0 and the previous move, as recorded), driven
    by the true executed moves for max(horizons) steps; the WAM feeds back its own frames and states. Frame MSE
    (pixels in [0, 1], 224x224) and PSNR (mean over frames) per horizon, next to copying the frame at t0 and the VAE's
    reconstruction (the ceiling), plus state errors and the success head (h = 1, teacher-forced)."""
    s = data.steps
    H = max(horizons)
    ep, last = s["episode"], data.ep_first + data.ep_len - 1
    rows = np.nonzero(np.r_[ep[1:] == ep[:-1], False])[0]               # t0 with at least one next observation
    rng = np.random.default_rng(seed)
    if max_windows and len(rows) > max_windows:
        rows = np.sort(rng.choice(rows, max_windows, replace=False))
    K, P = wam.cfg.history, wam.cfg.n_past
    acts = clip_move(np.nan_to_num(s["action"]), wam.max_delta)
    acc = {h: {"mse": [], "copy": [], "vae": [], "hand_cm": [], "obj_cm": [], "grip": []} for h in horizons}
    succ_p, succ_y = [], []
    for b0 in range(0, len(rows), wam.bs):
        r0 = rows[b0:b0 + wam.bs]
        first = data.ep_first[ep[r0]]
        lim = last[ep[r0]]
        # initial states from the record (as ``observe`` would have built them)
        hrows = np.stack([np.maximum(r0 - (K - 1 - k), first) for k in range(K)], 1)
        z = wam.encode(list(s["image"][hrows.reshape(-1)]))
        z = z.view(len(r0), K, *z.shape[1:])
        states = []
        for j, r in enumerate(r0):
            past = np.stack([acts[r - p] if r - p >= first[j] else PAD_ACTION for p in range(P, 0, -1)])
            g = s["goal_offset"][r]
            g = g.astype(np.float64) if np.isfinite(g).all() else None
            hand = s["state"][r, :3]
            states.append({"z": z[j], "past": past, "state": wam._sv(s["state"][r], s["object_offset"][r], g),
                           "text": wam._text({"env_name": str(data.eps["env_name"][ep[r]])}), "frame": s["image"][r],
                           "goal": None if g is None else g + wam._frame_vec(hand), "t": int(s["t"][r]), "success": 0.0})
        for h in range(1, H + 1):
            tgt = np.minimum(r0 + h, lim)
            valid = r0 + h <= lim
            a = np.where(valid[:, None], acts[np.minimum(r0 + h - 1, lim)], 0.0)
            states, frames, ex = wam.step(states, a)
            if h == 1:
                succ_p.append(ex["success_prob"])
                succ_y.append(s["success"][tgt])
            if h not in acc or not valid.any():
                continue
            real = s["image"][tgt][valid].astype(np.float32) / 255
            pred = np.stack(frames)[valid].astype(np.float32) / 255
            rec = np.stack(wam.decode(wam.encode(list(s["image"][tgt][valid])))).astype(np.float32) / 255
            copy = s["image"][r0][valid].astype(np.float32) / 255
            m = lambda x: ((x - real) ** 2).reshape(len(real), -1).mean(1)
            acc[h]["mse"] += list(m(pred))
            acc[h]["copy"] += list(m(copy))
            acc[h]["vae"] += list(m(rec))
            ps, ts = ex["state"][valid], s["state"][tgt][valid]
            acc[h]["hand_cm"] += list(np.linalg.norm(ps[:, :3] - ts[:, :3], axis=1))
            acc[h]["grip"] += list(np.abs(ps[:, 3] - ts[:, 3]))
            acc[h]["obj_cm"] += list(np.linalg.norm(ex["object_offset"][valid] - s["object_offset"][tgt][valid], axis=1))
    out = {"windows": int(len(rows))}
    for h in horizons:
        a = {k: np.asarray(v) for k, v in acc[h].items()}
        out[f"h{h}"] = {"n": int(len(a["mse"])), "mse": float(a["mse"].mean()), "psnr": float(_psnr(a["mse"]).mean()),
                        "copy_mse": float(a["copy"].mean()), "copy_psnr": float(_psnr(a["copy"]).mean()),
                        "vae_mse": float(a["vae"].mean()), "vae_psnr": float(_psnr(a["vae"]).mean()),
                        "hand_err_cm": float(a["hand_cm"].mean()), "obj_err_cm": float(a["obj_cm"].mean()),
                        "grip_err": float(a["grip"].mean())}
    p, y = np.concatenate(succ_p), np.concatenate(succ_y).astype(bool)
    pred = p > 0.5
    out["success_head"] = {"n": int(len(y)), "positives": int(y.sum()), "accuracy": float((pred == y).mean()),
                           "precision": float((pred & y).sum() / max(1, pred.sum())),
                           "recall": float((pred & y).sum() / max(1, y.sum())),
                           "balanced_accuracy": float(0.5 * ((pred & y).sum() / max(1, y.sum())
                                                             + (~pred & ~y).sum() / max(1, (~y).sum())))}
    return out


@torch.no_grad()
def imagine_episode(wam: MetaWorldWAM, data: EpisodeData, e: int) -> tuple[np.ndarray, list[np.ndarray]]:
    """Real frames of episode e and the WAM's frames imagined from its first frame with the episode's true moves."""
    s = data.steps
    r0, n = int(data.ep_first[e]), int(data.ep_len[e])
    st = data.start_states([r0])
    states = wam.init(st)
    frames = [s["image"][r0]]
    for t in range(n - 1):
        states, fr, _ = wam.step(states, s["action"][r0 + t][None])
        frames.append(fr[0])
    return s["image"][r0:r0 + n], frames


def save_strips(wam: MetaWorldWAM, data: EpisodeData, episodes: Sequence[int], path: str, max_len: int = 10) -> str:
    """PNG: per episode two rows, real (top) and imagined from the first frame with the true moves (bottom)."""
    from PIL import Image, ImageDraw
    rows = []
    for e in episodes:
        real, pred = imagine_episode(wam, data, int(e))
        n = min(max_len, len(real))
        hw = real[0].shape[0]
        pad = lambda fs: np.concatenate([np.asarray(f) for f in fs[:n]]
                                        + ([np.zeros((hw, hw * (max_len - n), 3), np.uint8)] if n < max_len else []), axis=1)
        top, bot = pad(list(real)), pad(pred)
        label = np.full((18, top.shape[1], 3), 255, np.uint8)
        img = Image.fromarray(label)
        ImageDraw.Draw(img).text((4, 3), f"{data.eps['env_name'][e]} (episode {e}): real (top) / imagined (bottom), "
                                          f"t = 0..{n - 1}", fill=(0, 0, 0))
        rows += [np.asarray(img), top, bot, np.full((6, top.shape[1], 3), 255, np.uint8)]
    Image.fromarray(np.concatenate(rows)).save(path)
    return path
