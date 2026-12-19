"""Value experts on the frozen native WAM (``vlmrl/wam/value_experts.py``): readouts, imagined futures, IQL training,
and the scorer's offline tests.

    # readouts of real traces (every row's V readout; every chunk transition's world readout; IQL labels)
    python scripts/wam_value_experts.py features --wam <wam.pt> --data 'data/libero_native/demos/*.npz' \
        --out feats/demos
    # the WAM's own imagined futures for the counterfactual moves of wam_move traces (the probe's commands, rebuilt from
    # the collection's seeds), each paired with its real outcome
    python scripts/wam_value_experts.py imagine --wam <wam.pt> --real feats/wammoves --hdf5-dir <hdf5> \\
        --tasks <the collection's --tasks> --per-shard 23 --wam-states 10 --out feats/wammoves_imag
    # IQL on the heads (the trunk frozen); --imag adds the imagined futures (imagination-aware Q)
    python scripts/wam_value_experts.py train --real feats/demos,feats/wammoves,... [--imag feats/wammoves_imag,...] \\
        --out runs/value_experts/q.pt
    # the tests: ranking of the probe's commands on real / imagined outcomes, V calibration (probe --save dirs);
    # a policy's imagined episodes against their real replays (libero_policy_replay.py)
    python scripts/wam_value_experts.py eval --wam <wam.pt> --experts q.pt --probe <probe save dir> ... --out eval.json

Rewards: 1 on the transition into the trace's first success (terminal), 0 otherwise; gamma = 0.99 per native step,
so a chunk (16 steps) bootstraps with 0.99 ** 16. Rows after the first success are dropped. Counterfactual move rows
(``wam_move`` traces before the move ends, ``policy_replay`` traces) weigh ``--cf-weight`` (5, OPTIMIST's upsampling of
the rare mistake / recovery windows).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vlmrl.wam.value_experts import GAMMA, ValueExperts, iql_loss, readout_v, readout_w, save_experts  # noqa: E402

CF_KINDS = ("wam_move", "policy_replay")


def shards(spec: str) -> list[str]:
    return [p for g in spec.split(",") for p in sorted(glob.glob(os.path.expanduser(g.strip())))
            if p.endswith(".npz") and ".latents-" not in p and not p.endswith(".tmp.npz")]


def load_wam(path, device):
    from vlmrl.wam.native_wam import NativeWAM
    return NativeWAM(path, device=device)


# ----------------------------------------------------------------------------- real readouts

class RealRows:
    """Every row of native shards, with what the WAM's readouts need: normalized latents (CPU, f16), the history row a
    chunk before, the previous / own chunk, the state, the instruction embedding; and the IQL labels."""

    def __init__(self, paths, w, R: int = 4):
        from vlmrl.wam.data import EpisodeData
        from vlmrl.wam.native import BLOCK
        from vlmrl.wam.train import NATIVE_PAD, load_vae, native_state, prepare_latents
        assert w.cfg.history == 2, "readouts: a history of two frames a chunk apart"
        vae, tag = load_vae(w.ckpt_path, w.dev)
        cams = ["agentview", "wrist"][:w.cfg.cameras]
        prepare_latents(paths, vae, tag, w.dev, cameras=cams)
        d = EpisodeData.load(paths, images=False, latents=tag, cameras=cams)
        self.data, s = d, d.steps
        ep = s["episode"]
        N = len(ep)
        first, last = d.ep_first[ep], d.ep_first[ep] + d.ep_len[ep] - 1
        self.N, self.R = N, R
        i = np.arange(N)
        acts = np.asarray(s["actions"], np.float32)
        fin = np.isfinite(acts).all((1, 2))
        bad = np.r_[0, np.cumsum(~fin)]
        chunk_ok = lambda r: (r >= 0) & (r + R <= N) & (bad[np.clip(r + R, 0, N)] - bad[np.clip(r, 0, N)] == 0)
        self.hist = np.maximum(i - R, first)                         # K = 2: the frame a chunk before (clamped)
        prev = i - R
        self.prev_ok = (prev >= first) & chunk_ok(prev)
        self.prev = np.maximum(prev, 0)
        self.tr_ok = (i + R <= last) & chunk_ok(i)                   # a whole chunk to the row a chunk later
        self.acts, self.pad = acts, NATIVE_PAD
        lm, ls = w.z_mean, w.z_std
        z = [torch.from_numpy(((np.asarray(s[f"latent_{c}"], np.float32) - lm) / ls).astype(np.float16)) for c in cams]
        self.z = torch.stack(z, 1) if len(cams) > 1 else z[0]       # [N, M, C, h, w]
        self.state = native_state(s)
        instr = [d.instruction(e) for e in range(d.n_episodes)]
        self.text = np.stack([w.text(x) for x in instr]).astype(np.float32)[ep]
        succ = np.asarray(s["success"], bool)
        first_succ = np.full(d.n_episodes, -1)
        for r in np.nonzero(succ)[0][::-1]:
            first_succ[ep[r]] = r
        self.ep_first_succ = np.where(first_succ >= 0, first_succ - d.ep_first, -1)
        fs = first_succ[ep]
        self.before = (fs < 0) | (i < fs)                            # rows before the trace's first success
        self.tr_ok &= self.before
        self.reward = ((fs >= 0) & (i < fs) & (i + R >= fs)).astype(np.float32)   # the transition into it
        steps = (np.asarray(s["t"])[np.maximum(fs, 0)] - np.asarray(s["t"])) * (fs >= 0)
        self.mc = np.where(fs >= 0, GAMMA ** np.maximum(steps, 0), 0.0).astype(np.float32)
        kinds = np.asarray(d.eps["kind"]) if "kind" in d.eps else np.full(d.n_episodes, "demo")
        self.kind = kinds[ep]
        t = np.asarray(s["t"])
        self.cf = np.zeros(N, bool)                                  # counterfactual move rows
        if "move_end" in d.eps:
            me = np.asarray(d.eps["move_end"])[ep]
            self.cf |= (self.kind == "wam_move") & (t < me)
        self.cf |= self.kind == "policy_replay"
        self.ep, self.t, self.block = ep, t, BLOCK

    def chunk(self, rows):
        R, B = self.R, self.block
        return self.acts[rows[:, None] + np.arange(R)].reshape(len(rows), R * B, 7)

    def context(self, rows, w):
        """Normalized (hist, past, state, text) of rows, as ``NativeWAM._batch`` builds them."""
        dev = w.dev
        hist = torch.stack([self.z[self.hist[rows]], self.z[rows]], 1).to(dev).float()
        past = np.where(self.prev_ok[rows][:, None, None], np.nan_to_num(self.chunk(self.prev[rows])), self.pad)
        past = (torch.as_tensor(past, device=dev) - w.a_mean) / w.a_std
        st = torch.nan_to_num((torch.as_tensor(self.state[rows], device=dev) - w.s_mean) / w.s_std)
        return hist, past[:, None], st, torch.as_tensor(self.text[rows], device=dev)


def cmd_features(a):
    w = load_wam(a.wam, a.device)
    w.ckpt_path = a.wam
    paths = shards(a.data)
    assert paths, a.data
    rr = RealRows(paths, w)
    os.makedirs(a.out, exist_ok=True)
    N, F = rr.N, None
    t0 = time.time()
    fv_mm = fw_mm = None
    for i in range(0, N, a.batch):
        rows = np.arange(i, min(N, i + a.batch))
        hist, past, st, text = rr.context(rows, w)
        fv = readout_v(w.model, hist, past, st, text)
        if fv_mm is None:
            F = fv.shape[1]
            fv_mm = np.lib.format.open_memmap(os.path.join(a.out, "fv.npy"), "w+", np.float16, (N, F))
            fw_mm = np.lib.format.open_memmap(os.path.join(a.out, "fw.npy"), "w+", np.float16, (N, F))
        fv_mm[rows] = fv.cpu().numpy().astype(np.float16)
        tr = rows[rr.tr_ok[rows]]
        if len(tr):
            h, p, s, tx = rr.context(tr, w)
            nxt = tr + rr.R
            z1 = rr.z[nxt].to(w.dev).float()
            s1 = torch.nan_to_num((torch.as_tensor(rr.state[nxt], device=w.dev) - w.s_mean) / w.s_std)
            act = (torch.as_tensor(np.nan_to_num(rr.chunk(tr)), device=w.dev) - w.a_mean) / w.a_std
            fw_mm[tr] = readout_w(w.model, h, p, s, tx, z1, s1, act).cpu().numpy().astype(np.float16)
        if (i // a.batch) % 50 == 0:
            print(f"{i + len(rows)}/{N} rows, {time.time() - t0:.0f}s", flush=True)
    fv_mm.flush()
    fw_mm.flush()
    d = rr.data
    np.savez(os.path.join(a.out, "meta.npz"), episode=rr.ep, t=rr.t, tr_ok=rr.tr_ok, before=rr.before,
             reward=rr.reward, mc=rr.mc, cf=rr.cf, kind=rr.kind.astype(str), R=rr.R,
             ep_env_name=np.asarray(d.eps["env_name"]).astype(str), ep_first=d.ep_first, ep_len=d.ep_len,
             ep_first_succ=rr.ep_first_succ,
             **{f"ep_{k}": np.asarray(v) for k, v in d.eps.items() if k not in ("env_name", "instruction")},
             paths=np.asarray(paths))
    print(f"features: {N} rows ({int(rr.tr_ok.sum())} transitions, {int(rr.cf.sum())} counterfactual), "
          f"{time.time() - t0:.0f}s -> {a.out}", flush=True)


# ----------------------------------------------------------------------------- imagined futures of wam_move traces

def wammoves_commands(a, meta) -> dict:
    """{(shard basename, trace index in shard): (world target cm, LIBERO grip, start grip)} for wam_move traces,
    rebuilt as ``libero_native_collect.py --source wammoves`` drew them (its jobs' seeds, the demonstrations' hdf5)."""
    import h5py
    from libero_wam_collect import Expert
    from libero_wam_probe import MOVES, perturb

    from vlmrl.envs.libero import parse_tasks
    from vlmrl.flexpi.libero_sim import waypoints
    from vlmrl.flexpi.server import VLM_TO_WORLD
    task_names = json.load(open(a.task_names)) if a.task_names else {}
    demo_ids = list(range(int(a.demos.split("-")[0]), int(a.demos.split("-")[1]) + 1))
    jobs = []
    for s, t in parse_tasks(a.tasks):
        for i in range(0, len(demo_ids), a.per_shard):
            jobs.append((s, t, demo_ids[i:i + a.per_shard], f"{s}_{t:02d}_{i // a.per_shard:03d}.npz"))
    want = {os.path.basename(str(p)) for p in meta["paths"]}
    out, bad = {}, 0
    for ji, (suite, tid, dids, name) in enumerate(jobs):
        if name not in want:
            continue
        rng = np.random.default_rng(a.seed * 100003 + ji)
        tname = task_names.get(f"{suite}:{tid}") or _task_name(suite, tid)
        with h5py.File(os.path.join(a.hdf5_dir, suite, f"{tname}_demo.hdf5")) as f:
            ks = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))
            demos = [(k, f["data"][ks[k]]["states"].shape[0], f["data"][ks[k]]["obs/ee_pos"][:],
                      f["data"][ks[k]]["actions"][:, 6]) for k in dids if k < len(ks)]
        z = np.load(os.path.join(os.path.dirname(str(meta["paths"][0])), name))
        e_demo, e_start, e_move = z["ep_demo"], z["ep_start"], z["ep_move"]
        first = np.searchsorted(z["episode"], np.arange(len(e_demo)))
        eef0 = z["eef"][first] / 100.0
        k_tr = 0
        for _ in range(a.wam_states):
            k, T, ee, g = demos[int(rng.integers(len(demos)))]
            t = int(rng.integers(5, max(6, T - 20)))
            wps = [(p, q) for p, q, i in waypoints(ee, g, index=True) if i > t]
            grip0 = 1.0 if g[t - 1] > 0 else -1.0
            for mi, kind in enumerate(MOVES):
                if k_tr >= len(e_demo):
                    break
                ok = e_demo[k_tr] == k and e_start[k_tr] == t and e_move[k_tr] == mi
                ref = Expert(wps).move(eef0[k_tr], grip0)
                mv = perturb(ref, kind, rng, a.max_delta)
                if ok:
                    tgt = (eef0[k_tr] + VLM_TO_WORLD @ mv[:3] / 100.0) * 100.0
                    g_l = 0.0 if abs(mv[3]) < 1e-6 else (1.0 if mv[3] < 0 else -1.0)
                    out[(name, k_tr)] = (tgt.astype(np.float32), g_l, grip0)
                else:
                    bad += 1
                k_tr += 1
    print(f"commands rebuilt: {len(out)} (mismatched {bad})", flush=True)
    return out


def _task_name(suite, tid):
    from vlmrl.flexpi.runtime import add_paths
    add_paths(os.environ.get("FLEXPI_REPO", os.path.expanduser("~/projects/flexpi_dev/flex-pi")),
              os.environ.get("LIBERO_ROOT", os.path.expanduser("~/projects/flexpi_dev/LIBERO-PRO")))
    from libero.libero import benchmark
    return benchmark.get_benchmark_dict()[suite]().get_task(tid).name


def imagine_pairs(w, starts, targets, grips, args):
    """Imagine one move per start (``imagine_moves`` with the pilot's executor: ``args.mode`` / ``project`` /
    ``track`` ...); returns per start its imagined transitions [(state before, state after, chunk)], the end states and
    ``imagine_moves``' info."""
    from vlmrl.wam.native_wam import imagine_moves
    trace = []
    end, info = imagine_moves(w, list(starts), targets, grips, args.mode, args.tol_cm, args.max_chunks,
                              project=args.project, radius_cm=args.radius_cm, track=args.track, trace=trace,
                              stop_first=args.stop_first)
    n = len(starts)
    cur, seq = list(starts), [[] for _ in range(n)]
    for live, chunks, after in trace:
        for k, i in enumerate(live):
            seq[i].append((cur[i], after[k], chunks[k]))
            cur[i] = after[k]
    return seq, end, info


def cmd_imagine(a):
    """Imagined futures of a real source's ``wam_move`` traces (``--real``: its features dir)."""
    w = load_wam(a.wam, a.device)
    meta = dict(np.load(os.path.join(a.real, "meta.npz"), allow_pickle=False))
    cmds = wammoves_commands(a, meta)
    from vlmrl.wam.data import EpisodeData  # noqa: F401
    paths = [str(p) for p in meta["paths"]]
    ep_first, ep_len = meta["ep_first"], meta["ep_len"]
    # the trace index of every episode within its shard
    shard_of, local = [], []
    for p in paths:
        z = np.load(p)
        ne = len(z["ep_kind"])
        shard_of += [os.path.basename(p)] * ne
        local += list(range(ne))
    t_row, R = meta["t"], int(meta["R"])
    from vlmrl.wam.native import decode_jpeg
    items = []
    for e in range(len(ep_first)):
        key = (shard_of[e], local[e])
        if key not in cmds or str(meta["ep_kind"][e]) != "wam_move":
            continue
        f0, L = int(ep_first[e]), int(ep_len[e])
        me = int(meta["ep_move_end"][e])
        k_end = min(L - 1, int(math.ceil((me - t_row[f0]) / 4.0)))      # rows: every 4 native steps
        items.append((e, f0, k_end, *cmds[key]))
    if a.max_items and len(items) > a.max_items:
        sel = np.random.default_rng(0).choice(len(items), a.max_items, replace=False)
        items = [items[i] for i in sorted(sel)]
    print(f"imagining {len(items)} counterfactual moves", flush=True)
    # start states from the shards' frames (as the probe / RL would: the row's frames, padded history)
    by_shard: dict = {}
    for it in items:
        by_shard.setdefault(shard_of[it[0]], []).append(it)
    rows_fv, rows_fw, lab = [], [], []
    t0 = time.time()
    done_n = 0
    batch = []

    def flush(batch):
        starts = w.init([{"frames": fr, "state": st, "grip": g0} for fr, st, g0, _ in batch],
                        [b[3]["instr"] for b in batch])
        tg = np.stack([b[3]["target"] for b in batch])
        gr = np.array([b[3]["grip"] for b in batch], np.float32)
        seq, _, _ = imagine_pairs(w, starts, tg, gr, a)
        pre, nxt, ch, meta_l = [], [], [], []
        for b, sq in zip(batch, seq):
            it = b[3]
            n_im, f0, k_end, fs = len(sq), it["f0"], it["k_end"], it["fs"]
            for j, (p, q, c) in enumerate(sq, 1):
                # imagined chunk j <-> the real trace: the last one with the real move's end (reward: the first
                # success during the real move), earlier ones with the real chunk j while the real move lasted
                if j == n_im:
                    hi = k_end
                    r = float(0 < fs <= k_end)
                elif j * R <= k_end:
                    lo, hi = (j - 1) * R, j * R
                    if 0 <= fs <= lo:                     # the real trace had already succeeded
                        continue
                    r = float(lo < fs <= hi)
                else:
                    continue
                pre.append(p)
                nxt.append(q)
                ch.append(c)
                meta_l.append((it["e"], j, n_im, f0 + hi, r))
        for i in range(0, len(pre), 256):
            fv = readout_v(w.model, *w._batch(pre[i:i + 256]))
            sl = slice(i, i + 256)
            hist, past, st, text = w._batch(pre[sl])
            z1 = torch.stack([s["z"][-1] for s in nxt[sl]])
            s1 = torch.nan_to_num((torch.as_tensor(np.stack([s["state"] for s in nxt[sl]]), device=w.dev) - w.s_mean)
                                  / w.s_std)
            act = (torch.as_tensor(np.stack(ch[sl]), device=w.dev) - w.a_mean) / w.a_std
            fw = readout_w(w.model, hist, past, st, text, z1, s1, act)
            rows_fv.append(fv.cpu().numpy().astype(np.float16))
            rows_fw.append(fw.cpu().numpy().astype(np.float16))
        lab.extend(meta_l)

    instr_of = {}
    for name, its in by_shard.items():
        p = [x for x in paths if os.path.basename(x) == name][0]
        z = np.load(p)
        first = np.searchsorted(z["episode"], np.arange(len(z["ep_kind"])))
        for it in its:
            e, f0, k_end, tgt, g_l, grip0 = it
            r0 = first[local[e]]
            frames = [decode_jpeg(z["agentview"][r0]), decode_jpeg(z["wrist"][r0])]
            st = np.r_[z["eef"][r0], z["rot"][r0], z["fingers"][r0], z["objects"][r0].reshape(-1)].astype(np.float32)
            ins = instr_of.setdefault(name + str(local[e]), str(z["ep_instruction"][local[e]]))
            fs = int(meta["ep_first_succ"][e])
            batch.append((frames, st, grip0, {"e": e, "f0": f0, "k_end": k_end, "target": tgt, "grip": g_l,
                                              "instr": ins, "fs": fs}))
            if len(batch) >= a.batch:
                flush(batch)
                done_n += len(batch)
                batch = []
                print(f"{done_n}/{len(items)} moves, {len(lab)} labelled chunks, {time.time() - t0:.0f}s", flush=True)
    if batch:
        flush(batch)
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "fv.npy"), np.concatenate(rows_fv))
    np.save(os.path.join(a.out, "fw.npy"), np.concatenate(rows_fw))
    lab = np.asarray(lab, np.float64)
    np.savez(os.path.join(a.out, "meta.npz"), episode=lab[:, 0].astype(np.int64), chunk=lab[:, 1].astype(np.int64),
             n_chunks=lab[:, 2].astype(np.int64), next_row=lab[:, 3].astype(np.int64),
             reward=lab[:, 4].astype(np.float32),
             real=np.asarray(a.real), disc_steps=np.full(len(lab), 16, np.int64))
    print(f"imagined pairs: {len(lab)} -> {a.out}, {time.time() - t0:.0f}s", flush=True)


def cmd_policy_pairs(a):
    """Imagination-aware pairs from a policy's imagined episodes (``libero_policy_replay.py imagine``) and their real
    replays (``replay``; ``--real``: the features dir of the replays' native traces): every imagined move's last chunk,
    labelled with the real move's end (reward: the real first success during that move)."""
    w = load_wam(a.wam, a.device)
    meta = dict(np.load(os.path.join(a.real, "meta.npz"), allow_pickle=False))
    eps = {e["id"]: e for e in json.load(open(os.path.join(a.dir, "episodes.json")))}
    rep = json.load(open(os.path.join(a.dir, "replay.json")))
    off, base = {}, 0
    for p in meta["paths"]:
        off[os.path.basename(str(p))] = base
        base += len(np.load(str(p))["ep_kind"])
    ep_first, ep_len, fs_all, t_row = meta["ep_first"], meta["ep_len"], meta["ep_first_succ"], meta["t"]
    fvs, fws, lab = [], [], []
    for r in rep:
        e = eps.get(r["id"])
        if e is None or not e.get("save") or r["shard"] not in off:
            continue
        g = off[r["shard"]] + r["trace"]
        f0, L, fs = int(ep_first[g]), int(ep_len[g]), int(fs_all[g])
        d = dict(np.load(os.path.join(a.dir, e["save"]), allow_pickle=False))
        if "move_chunk" not in d:
            continue
        idx = d["move_index"] if "move_index" in d else np.arange(len(d["move_chunk"]))
        ends = [0] + [min(L - 1, int(math.ceil((x - t_row[f0]) / 4.0))) for x in r["move_ends"]]
        pre, nxt, ch, rows = [], [], [], []
        for j, m in enumerate(idx):
            if m >= len(r["move_ends"]):
                break
            prev_end, k_end = ends[m], ends[m + 1]
            if 0 <= fs <= prev_end and m > 0:            # the real episode had already succeeded
                break
            rew = float(prev_end < fs <= k_end) if fs >= 0 else 0.0
            st = lambda k, i: {"z": torch.as_tensor(np.asarray(d[f"{k}_z"][i], np.float32), device=w.dev),
                               "past": d[f"{k}_past"][i], "state": d[f"{k}_state"][i], "text": d["text"]}
            pre.append(st("move_pre", j))
            nxt.append(st("move_next", j))
            ch.append(d["move_chunk"][j])
            rows.append((g, m, len(idx), f0 + k_end, rew, int(e["group"]), int(e["id"])))
        if not pre:
            continue
        hist, past, sst, text = w._batch(pre)
        fvs.append(readout_v(w.model, hist, past, sst, text).cpu().numpy().astype(np.float16))
        z1 = torch.stack([x["z"][-1] for x in nxt])
        s1 = torch.nan_to_num((torch.as_tensor(np.stack([x["state"] for x in nxt]), device=w.dev) - w.s_mean) / w.s_std)
        act = (torch.as_tensor(np.stack(ch), device=w.dev) - w.a_mean) / w.a_std
        fws.append(readout_w(w.model, hist, past, sst, text, z1, s1, act).cpu().numpy().astype(np.float16))
        lab.extend(rows)
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "fv.npy"), np.concatenate(fvs))
    np.save(os.path.join(a.out, "fw.npy"), np.concatenate(fws))
    lab = np.asarray(lab, np.float64)
    np.savez(os.path.join(a.out, "meta.npz"), episode=lab[:, 0].astype(np.int64), chunk=lab[:, 1].astype(np.int64),
             n_chunks=lab[:, 2].astype(np.int64), next_row=lab[:, 3].astype(np.int64),
             reward=lab[:, 4].astype(np.float32),
             group=lab[:, 5].astype(np.int64), ep_id=lab[:, 6].astype(np.int64), real=np.asarray(a.real),
             disc_steps=np.full(len(lab), 16, np.int64))
    print(f"policy pairs: {len(lab)} imagined moves -> {a.out}", flush=True)


def probe_commands(a, task_names=None) -> dict:
    """Per probe state (``suite:tid#si``) as ``libero_native_probe.py`` drew it (``--set train`` / ``heldout``; its
    job seeds): the demonstration's hand at the start (``_hand``, cm), its remaining waypoints and grip (``_wps``) and
    the rng state before the commands' perturbations (``_rng``), for re-imagining saved rows."""
    import h5py
    from libero_wam_probe import MOVES

    from vlmrl.envs.libero import parse_tasks
    from vlmrl.flexpi.libero_sim import waypoints
    out = {}
    for i, (suite, tid) in enumerate(parse_tasks(a.tasks)):
        rng = np.random.default_rng(a.seed * 1009 + i)
        base = "_".join(suite.split("_")[:2])
        with h5py.File(os.path.join(a.hdf5_dir, base, f"{_task_name(base, tid)}_demo.hdf5")) as f:
            ks = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))
            lo, _, hi = a.demos.partition("-")
            ks = ks[int(lo):int(hi) + 1] if a.set == "train" else ks
            demos = [(f["data"][k]["states"].shape[0], f["data"][k]["obs/ee_pos"][:], f["data"][k]["actions"][:, 6])
                     for k in ks]
        for si in range(a.states):
            T, ee, g = demos[int(rng.integers(len(demos)))]
            t = int(rng.integers(5, max(6, T - 20)))
            wps = [(p, q) for p, q, j in waypoints(ee, g, index=True) if j > t]
            grip0 = 1.0 if g[t - 1] > 0 else -1.0
            out[(f"{suite}:{tid}#{si}", "_hand")] = ee[t] * 100.0
            out[(f"{suite}:{tid}#{si}", "_wps")] = (wps, grip0)
            # the expert's move needs the simulator's hand after the restore (the saved start state's): the
            # perturbations are drawn in cmd_reimagine from this rng state; here only the draws are skipped
            out[(f"{suite}:{tid}#{si}", "_rng")] = rng.bit_generator.state
            for kind in MOVES:
                if kind == "random":
                    rng.normal(size=3)
                    rng.uniform(4.0, a.max_delta)
    return out


def cmd_reimagine(a):
    """Re-imagine saved probe rows (``libero_native_probe.py --save``) with the fixed imagination (start grip and
    stop-first, as ``NativeLiberoWAM`` now runs it): arrays ``imagfix_*`` in ``<row>.fix.npz``."""
    import torch as _t  # noqa: F401
    from libero_wam_collect import Expert
    from libero_wam_probe import MOVES, perturb

    from vlmrl.flexpi.server import VLM_TO_WORLD
    from vlmrl.wam.native_wam import imagine_moves
    w = load_wam(a.wam, a.device)
    cmds = probe_commands(a)
    rows = json.load(open(os.path.join(a.probe, "rows.json")))
    by: dict = {}
    for r in rows:
        by.setdefault(r["state"], []).append(r)
    err = []
    for key, rs in by.items():
        d0 = dict(np.load(os.path.join(a.probe, rs[0]["save"]), allow_pickle=False))
        hand = d0["start_state"][0, 0:3].astype(np.float64)
        err.append(float(np.linalg.norm(hand - cmds[(key, "_hand")])))
        wps, grip0 = cmds[(key, "_wps")]
        rng = np.random.default_rng()
        rng.bit_generator.state = cmds[(key, "_rng")]
        ref = Expert(wps).move(hand / 100.0, grip0)
        moves = {k: perturb(ref, k, rng, a.max_delta) for k in MOVES}
        start = {"z": torch.as_tensor(d0["start_z"][0].astype(np.float32), device=w.dev),
                 "past": d0["start_past"][0].copy(), "state": d0["start_state"][0], "text": d0["text"],
                 "success": 0.0, "value": 0.0, "frame": None, "cam": None}
        start["past"][:, 6] = grip0
        kinds = [r["move"] for r in rs]
        tg = np.stack([(hand / 100.0 + VLM_TO_WORLD @ moves[k][:3] / 100.0) * 100.0 for k in kinds])
        gl = [0.0 if abs(moves[k][3]) < 1e-6 else (1.0 if moves[k][3] < 0 else -1.0) for k in kinds]
        trace = []
        st0 = [dict(start) for _ in kinds]
        imagine_moves(w, st0, tg, gl, "none", a.tol_cm, 4, project="trust", radius_cm=3.0, track="plan",
                      trace=trace, stop_first=True)
        for j, r in enumerate(rs):
            seq, cur = [], st0[j]
            for live, chunks, after in trace:
                if j in live:
                    k = live.index(j)
                    seq.append((cur, chunks[k], after[k]))
                    cur = after[k]
            d = {}
            if seq:
                st = lambda xs, k: np.stack([np.asarray(x[k].cpu().numpy() if hasattr(x[k], "cpu") else x[k])
                                             for x in xs])
                pre, nxt = [x[0] for x in seq], [x[2] for x in seq]
                d = {"imagfix_pre_z": st(pre, "z").astype(np.float16), "imagfix_pre_past": st(pre, "past"),
                     "imagfix_pre_state": st(pre, "state"), "imagfix_next_z": st(nxt, "z").astype(np.float16),
                     "imagfix_next_past": st(nxt, "past"), "imagfix_next_state": st(nxt, "state"),
                     "imagfix_chunks": np.stack([np.asarray(x[1], np.float32) for x in seq]),
                     "imagfix_success": np.array([nxt[-1]["success"]]), "imagfix_value": np.array([nxt[-1]["value"]])}
            r["imagfix_chunks"] = len(seq)
            np.savez(os.path.join(a.probe, r["save"].replace(".npz", ".fix.npz")), **d)
    json.dump(rows, open(os.path.join(a.probe, "rows.json"), "w"))
    print(f"re-imagined {len(rows)} rows of {len(by)} states; start hand vs the demonstration's: median "
          f"{np.median(err):.2f} cm, max {np.max(err):.2f} cm; no-chunk moves "
          f"{np.mean([r['imagfix_chunks'] == 0 for r in rows]):.2f}", flush=True)


def cmd_probe2(a):
    """Go / no-go #2 of saved probe rows for each imagination: ``nofix`` (as the pilots ran it), ``grip`` (the start
    grip fixed: the probe's own), ``fixed`` (start grip and stop-first, ``reimagine``): the probe's ``summarize`` on
    the rows with that imagination's end state (hand / goal object / success / value)."""
    from libero_native_probe import summarize
    out = {}
    for pd in a.probe:
        rows = json.load(open(os.path.join(pd, "rows.json")))
        res = {}
        for var, prefix in (("nofix", "imagnf"), ("grip", "imag"), ("fixed", "imagfix")):
            vrows = []
            for r in rows:
                f = os.path.join(pd, r["save"])
                d = dict(np.load(f.replace(".npz", ".fix.npz") if prefix == "imagfix" else f, allow_pickle=False))
                if prefix == "imagfix" and not os.path.exists(f.replace(".npz", ".fix.npz")):
                    break
                if f"{prefix}_next_state" in d and len(d[f"{prefix}_next_state"]):
                    e = d[f"{prefix}_next_state"][-1]
                    succ = float(d["imagfix_success"][0]) if prefix == "imagfix" else None
                    val = float(d["imagfix_value"][0]) if prefix == "imagfix" else None
                    n_ch = len(d[f"{prefix}_next_state"])
                else:                                    # no chunk: the start state
                    e = dict(np.load(f, allow_pickle=False))["start_state"][0]
                    succ, val, n_ch = 0.0, 0.0, 0
                x = dict(r)
                x["imag_hand"], x["imag_obj"] = e[0:3].tolist(), e[8:11].tolist()
                x["chunks"] = n_ch
                if prefix == "imagnf":
                    x["wam/value_reach"], x["wam/value"] = r["wamnf/value_reach"], r["wamnf/value"]
                elif prefix == "imagfix":
                    tgt, ob, hd = e[11:14], e[8:11], e[0:3]
                    fin = lambda v: np.isfinite(v).all()
                    dob = -float(np.linalg.norm(tgt - ob)) if fin(tgt) and fin(ob) and fin(r["real_obj"]) else np.nan
                    dha = -float(np.linalg.norm(ob - hd)) if fin(ob) else np.nan
                    x["wam/value_reach"], x["wam/value"] = [float(succ >= 0.5), val, dob, dha], [val]
                vrows.append(x)
            if len(vrows) != len(rows):
                continue
            by: dict = {}
            for x in vrows:
                by.setdefault(x["state"], []).append(x)
            for x in vrows:
                others = [y for y in by[x["state"]] if y is not x]
                x["hand_err"] = float(np.linalg.norm(np.subtract(x["imag_hand"], x["real_hand"])))
                x["hand_err_other"] = float(np.mean([np.linalg.norm(np.subtract(x["imag_hand"], y["real_hand"]))
                                                     for y in others]))
                x["obj_err"] = float(np.linalg.norm(np.subtract(x["imag_obj"], x["real_obj"])))
                x["obj_err_other"] = float(np.mean([np.linalg.norm(np.subtract(x["imag_obj"], y["real_obj"]))
                                                    for y in others]))
                for k in [k for k in x if k.startswith("wamnf/")]:
                    x.pop(k)
            sm = summarize(vrows)
            keep = ("hand_err_cm", "hand_closer_to_own", "imagined_chunks", "moved_object", "moved_object_pairs",
                    "moved_object_given_chunks", "rank_vs_success_then_moves", "truth_success_after_finish")
            res[var] = {k: sm[k] for k in keep if k in sm}
            for k in ("rank_vs_success_then_moves",):
                res[var][k] = {kk: v for kk, v in sm[k].items() if kk in ("wam/value_reach", "wam/value",
                                                                          "wam/obj_reach", "real/value_reach")}
        out[pd] = res
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


# ----------------------------------------------------------------------------- training

class FeatureSet:
    """Real readouts of several sources (kept on ``store``: the GPU, or the CPU for large sets), with global row
    offsets, and imagined pairs pointing into them for their successors' V. ``batch`` draws real transitions with
    probability proportional to their weight (counterfactual rows ``cf_weight``) and a share of imagined pairs."""

    def __init__(self, real_dirs, imag_dirs, device, cf_weight=5.0, imag_weight=1.0, val_frac=0.05, seed=0,
                 skip_kinds=(), store="cuda"):
        fv, fw, self.src = [], [], {}
        off = 0
        rows = {k: [] for k in ("i", "nxt", "r", "w", "val", "mc", "kind")}
        rng = np.random.default_rng(seed)
        for d in real_dirs:
            m = np.load(os.path.join(d, "meta.npz"), allow_pickle=False)
            n = len(m["episode"])
            fv.append(torch.from_numpy(np.load(os.path.join(d, "fv.npy"), mmap_mode="r")[:]))
            fw.append(torch.from_numpy(np.load(os.path.join(d, "fw.npy"), mmap_mode="r")[:]))
            R = int(m["R"])
            ok = m["tr_ok"] & ~np.isin(m["kind"], list(skip_kinds))
            idx = np.nonzero(ok)[0]
            val_ep = rng.random(len(m["ep_first"])) < val_frac
            rows["i"].append(idx + off)
            rows["nxt"].append(idx + R + off)
            rows["r"].append(m["reward"][idx])
            rows["w"].append(np.where(m["cf"][idx], cf_weight, 1.0))
            rows["val"].append(val_ep[m["episode"][idx]])
            rows["mc"].append(m["mc"][idx])
            rows["kind"].append(m["kind"][idx])
            self.src[os.path.abspath(d)] = (off, val_ep)
            off += n
        self.store, self.device = torch.device(store), device
        self.fv, self.fw = torch.cat(fv).to(self.store), torch.cat(fw).to(self.store)
        self.real = {k: np.concatenate(rows[k]) for k in rows}
        im = {k: [] for k in ("fv", "fw", "nxt", "r", "val")}
        for d in imag_dirs or []:
            m = np.load(os.path.join(d, "meta.npz"), allow_pickle=False)
            off_r, val_ep = self.src[os.path.abspath(str(m["real"]))]
            im["fv"].append(torch.from_numpy(np.load(os.path.join(d, "fv.npy"))))
            im["fw"].append(torch.from_numpy(np.load(os.path.join(d, "fw.npy"))))
            im["nxt"].append(m["next_row"] + off_r)
            im["r"].append(m["reward"])
            im["val"].append(val_ep[m["episode"]])
        self.n_imag = sum(len(x) for x in im["r"])
        if self.n_imag:
            self.ifv, self.ifw = torch.cat(im["fv"]).to(self.store), torch.cat(im["fw"]).to(self.store)
            self.imag = {k: np.concatenate(im[k]) for k in ("nxt", "r", "val")}
        self.imag_weight = imag_weight
        r = self.real
        self.pools = {v: np.nonzero(r["val"] == v)[0] for v in (False, True)}
        w = r["w"][self.pools[False]]
        self.cdf = np.cumsum(w) / w.sum()
        if self.n_imag:
            self.ipools = {v: np.nonzero(self.imag["val"] == v)[0] for v in (False, True)}
        print(f"features: {len(r['i'])} real transitions ({int(r['val'].sum())} val), {self.n_imag} imagined "
              f"({int(self.imag['val'].sum()) if self.n_imag else 0} val), F={self.fv.shape[1]}", flush=True)

    def batch(self, n, rng, val=False, imag_frac=0.0):
        r, dev = self.real, self.device
        n_im = int(round(n * imag_frac)) if self.n_imag and len(self.ipools[val]) else 0
        pool = self.pools[val]
        k = pool[np.searchsorted(self.cdf, rng.random(n - n_im))] if not val else pool[rng.integers(len(pool),
                                                                                                    size=n - n_im)]
        g = lambda t, i: t[torch.as_tensor(i, device=self.store)].to(dev, non_blocking=True).float()
        T = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev)
        fv, fw, fn = g(self.fv, r["i"][k]), g(self.fw, r["i"][k]), g(self.fv, r["nxt"][k])
        rew, w, vm = T(r["r"][k]), torch.ones(len(k), device=dev), torch.ones(len(k), device=dev)
        if n_im:
            j = self.ipools[val][rng.integers(len(self.ipools[val]), size=n_im)]
            fv, fw = torch.cat([fv, g(self.ifv, j)]), torch.cat([fw, g(self.ifw, j)])
            fn = torch.cat([fn, g(self.fv, self.imag["nxt"][j])])
            rew = torch.cat([rew, T(self.imag["r"][j])])
            w = torch.cat([w, torch.full((n_im,), self.imag_weight, device=dev)])
            vm = torch.cat([vm, torch.zeros(n_im, device=dev)])
        return {"fv": fv, "fw": fw, "fn": fn, "r": rew, "done": rew, "w": w, "vm": vm, "n_real": len(k),
                "mc": T(r["mc"][k]), "disc": torch.full_like(rew, GAMMA ** 16)}


def _last_tr_row(m, f0, k_end):
    """The real transition that ends a command at row ``f0 + k_end`` (the last whole chunk before it, before the
    trace's success), or None (the command did nothing)."""
    R = int(m["R"])
    r = f0 + max(k_end - R, 0)
    while r >= f0 and not m["tr_ok"][r]:
        r -= 1
    return r if k_end > 0 and r >= f0 else None


def sibling_sets(a) -> list:
    """Groups of siblings (futures from the same state) with a real ordering, for the ranking loss: each set is
    (fv [N, F], fw [N, F], key [N] (larger is better), group [N], name). ``wam_move``: the 7 commands of a state, keyed
    by success after the finisher, then fewer finisher moves, on the real last chunk of each command and on its own
    imagined last chunk; policy replays: the 8 episodes of a start, keyed by the real return, on the real last chunk
    and on the imagined last chunk."""
    out = []
    if a.rank_wammoves:
        real, imag = a.rank_wammoves.split(",")
        m = dict(np.load(os.path.join(real, "meta.npz"), allow_pickle=False))
        fv_m, fw_m = np.load(os.path.join(real, "fv.npy"), mmap_mode="r"), np.load(os.path.join(real, "fw.npy"),
                                                                                  mmap_mode="r")
        t_row = m["t"]
        keys, groups, rows = {}, {}, {}
        for e in range(len(m["ep_first"])):
            if str(m["ep_kind"][e]) != "wam_move":
                continue
            f0, L = int(m["ep_first"][e]), int(m["ep_len"][e])
            k_end = min(L - 1, int(math.ceil((int(m["ep_move_end"][e]) - t_row[f0]) / 4.0)))
            fm = int(m["ep_finish_moves"][e])
            keys[e] = (1000.0 - fm) if fm >= 0 else 0.0
            groups[e] = hash((str(m["ep_env_name"][e]), int(m["ep_demo"][e]), int(m["ep_start"][e]))) % (1 << 62)
            r = _last_tr_row(m, f0, k_end)
            if r is not None:
                rows[e] = r
        es = sorted(rows)
        idx = np.array([rows[e] for e in es])
        out.append((torch.from_numpy(np.asarray(fv_m[idx])), torch.from_numpy(np.asarray(fw_m[idx])),
                    np.array([keys[e] for e in es]), np.array([groups[e] for e in es]), "wam_move real"))
        mi = dict(np.load(os.path.join(imag, "meta.npz"), allow_pickle=False))
        last = np.nonzero(mi["chunk"] == mi["n_chunks"])[0]
        last = np.array([i for i in last if int(mi["episode"][i]) in keys])
        ifv, ifw = np.load(os.path.join(imag, "fv.npy"), mmap_mode="r"), np.load(os.path.join(imag, "fw.npy"),
                                                                                 mmap_mode="r")
        out.append((torch.from_numpy(np.asarray(ifv[last])), torch.from_numpy(np.asarray(ifw[last])),
                    np.array([keys[int(mi["episode"][i])] for i in last]),
                    np.array([groups[int(mi["episode"][i])] for i in last]), "wam_move imagined"))
    for spec in (a.rank_policy.split(",") if a.rank_policy else []):
        pdir, real, pairs = spec.split(":")                 # policy dir : its replays' features : its pairs
        rep = {r["id"]: r for r in json.load(open(os.path.join(pdir, "replay.json")))}
        mp = dict(np.load(os.path.join(pairs, "meta.npz"), allow_pickle=False))
        pfv, pfw = np.load(os.path.join(pairs, "fv.npy"), mmap_mode="r"), np.load(os.path.join(pairs, "fw.npy"),
                                                                                  mmap_mode="r")
        lastp = {}
        for i, (e, c) in enumerate(zip(mp["ep_id"], mp["chunk"])):
            if e not in lastp or c > mp["chunk"][lastp[e]]:
                lastp[e] = i
        ids = sorted(e for e in lastp if int(e) in rep)
        li = np.array([lastp[e] for e in ids])
        g = np.array([hash((pdir, int(mp["group"][lastp[e]]))) % (1 << 62) for e in ids])
        key = np.array([rep[int(e)]["return"] for e in ids])
        out.append((torch.from_numpy(np.asarray(pfv[li])), torch.from_numpy(np.asarray(pfw[li])), key, g,
                    f"{os.path.basename(pdir)} imagined"))
        m = dict(np.load(os.path.join(real, "meta.npz"), allow_pickle=False))
        off, base = {}, 0
        for p in m["paths"]:
            off[os.path.basename(str(p))] = base
            base += len(np.load(str(p))["ep_kind"])
        rfv, rfw = np.load(os.path.join(real, "fv.npy"), mmap_mode="r"), np.load(os.path.join(real, "fw.npy"),
                                                                                 mmap_mode="r")
        epg = {e["id"]: e["group"] for e in json.load(open(os.path.join(pdir, "episodes.json")))}
        rr, kk, gg = [], [], []
        for r in rep.values():
            if not r["move_ends"] or r["shard"] not in off:
                continue
            ge = off[r["shard"]] + r["trace"]
            f0 = int(m["ep_first"][ge])
            k_end = min(int(m["ep_len"][ge]) - 1, int(math.ceil((r["move_ends"][-1] - m["t"][f0]) / 4.0)))
            row = _last_tr_row(m, f0, k_end)
            if row is None:
                continue
            rr.append(row)
            kk.append(r["return"])
            gg.append(hash((pdir, int(epg[r["id"]]))) % (1 << 62))
        rr = np.array(rr)
        out.append((torch.from_numpy(np.asarray(rfv[rr])), torch.from_numpy(np.asarray(rfw[rr])), np.array(kk),
                    np.array(gg), f"{os.path.basename(pdir)} real"))
    return out


class SiblingPairs:
    """Every ordered pair (better, worse) of siblings with different keys, over the sets, on ``device``."""

    def __init__(self, sets, device):
        fv, fw, A, B, off = [], [], [], [], 0
        for sfv, sfw, key, grp, name in sets:
            by: dict = {}
            for i, g in enumerate(grp):
                by.setdefault(int(g), []).append(i)
            n0 = len(A)
            for ii in by.values():
                for i in ii:
                    for j in ii:
                        if key[i] > key[j] + 1e-9:
                            A.append(off + i)
                            B.append(off + j)
            print(f"ranking: {name}: {len(key)} siblings in {len(by)} groups, {len(A) - n0} pairs", flush=True)
            fv.append(sfv)
            fw.append(sfw)
            off += len(key)
        self.fv, self.fw = torch.cat(fv).to(device), torch.cat(fw).to(device)
        self.A, self.B = torch.as_tensor(A, device=device), torch.as_tensor(B, device=device)

    def loss(self, net, n, gen, temp: float = 0.05):
        k = torch.randint(len(self.A), (n,), device=self.A.device, generator=gen)
        a, b = self.A[k], self.B[k]
        qa = net.Q(self.fv[a].float(), self.fw[a].float())
        qb = net.Q(self.fv[b].float(), self.fw[b].float())
        return torch.nn.functional.softplus(-(qa - qb) / temp).mean()


def cmd_train(a):
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(a.seed)
    fs = FeatureSet(a.real.split(","), a.imag.split(",") if a.imag else [], dev, a.cf_weight, a.imag_weight,
                    seed=a.seed, skip_kinds=tuple(a.skip_kinds.split(",")) if a.skip_kinds else (), store=a.store)
    rng = np.random.default_rng(a.seed)
    net = ValueExperts(fs.fv.shape[1], a.hidden, a.n_q, a.dropout).to(dev)
    opt = torch.optim.AdamW([p for n, p in net.named_parameters() if not n.startswith("q_target")], lr=a.lr,
                            weight_decay=a.weight_decay)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    sib = SiblingPairs(sibling_sets(a), dev) if (a.rank_wammoves or a.rank_policy) and a.rank_weight > 0 else None
    log = []
    t0 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    for step in range(1, a.steps + 1):
        lr = a.lr * min(1.0, step / 500) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        net.train()
        b = fs.batch(a.batch, rng, imag_frac=a.imag_frac)
        hw = torch.poisson(torch.ones(a.n_q, len(b["r"]), device=dev), generator=gen) if a.n_q > 1 else None
        loss, parts = iql_loss(net, b["fv"], b["fw"], b["fn"], b["r"], b["done"], b["disc"], b["vm"], b["w"], hw,
                               a.expectile)
        if sib is not None:                              # siblings ranked as the real outcomes rank them
            lr_ = sib.loss(net, a.rank_batch, gen, a.rank_temp)
            loss = loss + a.rank_weight * lr_
            parts["rank_loss"] = lr_.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        net.polyak(a.target_decay)
        if step % a.log_every == 0 or step == a.steps:
            net.eval()
            with torch.no_grad():
                vb = fs.batch(4096, np.random.default_rng(1), val=True, imag_frac=a.imag_frac)
                _, vp = iql_loss(net, vb["fv"], vb["fw"], vb["fn"], vb["r"], vb["done"], vb["disc"], vb["vm"],
                                 vb["w"], None, a.expectile)
                nr = vb["n_real"]
                v = net.V(vb["fv"][:nr])
                mc = vb["mc"]
                vp["v_mc_corr"] = float(torch.corrcoef(torch.stack([v, mc]))[0, 1])
                vp["v_mc_mae"] = float((v - mc).abs().mean())
            rec = {"step": step, "lr": lr, **{f"train/{k}": v for k, v in parts.items()},
                   **{f"val/{k}": v for k, v in vp.items()}, "time": time.time() - t0}
            log.append(rec)
            print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
    save_experts(a.out, net, {"args": vars(a), "log": log})
    print(f"saved {a.out}", flush=True)


# ----------------------------------------------------------------------------- evaluation

def _prefer(kx, ky, margins):
    from libero_wam_probe import prefer_keys
    return prefer_keys(kx, ky, margins)


def rank_accuracy(groups: dict, truth_key, score_key, tm=(0.5, 1.0), sm=(0.0,)) -> dict:
    """Over pairs within each group whose truth differs, how often the score orders them as the truth (ties: 0.5)."""
    hits = []
    for rs in groups.values():
        for i, x in enumerate(rs):
            for y in rs[i + 1:]:
                t = _prefer(truth_key(x), truth_key(y), tm)
                if t == 0.5:
                    continue
                kx, ky = score_key(x), score_key(y)
                if not (np.isfinite(kx).all() and np.isfinite(ky).all()):
                    continue
                s = _prefer(kx, ky, sm)
                hits.append(1.0 if s == t else 0.5 if s == 0.5 else 0.0)
    return {"accuracy": round(float(np.mean(hits)), 3) if hits else None, "pairs": len(hits)}


def calibration(v, success, bins=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01)) -> list:
    v, success = np.asarray(v, float), np.asarray(success, float)
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (v >= lo) & (v < hi)
        if m.any():
            out.append({"bin": [lo, min(hi, 1.0)], "n": int(m.sum()), "v_mean": round(float(v[m].mean()), 3),
                        "success": round(float(success[m].mean()), 3)})
    return out


def _states_from_save(w, d, prefix):
    """NativeWAM episode states saved by the probe (``--save``): arrays ``<prefix>_z`` [n, K, M, C, h, w],
    ``_past`` [n, H, 7], ``_state`` [n, 14] and the text."""
    out = []
    for z, p, s in zip(d[f"{prefix}_z"], d[f"{prefix}_past"], d[f"{prefix}_state"]):
        out.append({"z": torch.as_tensor(np.asarray(z, np.float32), device=w.dev), "past": np.asarray(p, np.float32),
                    "state": np.asarray(s, np.float32), "text": d["text"]})
    return out


def score_probe_row(scorers, w, f, row=None):
    """Scores of one saved probe row (``libero_native_probe.py --save``; ``<row>.fix.npz`` from ``reimagine``): every
    scorer's Q of the last real / imagined chunk (``imag``: the grip fix; ``imagnf``: imagination as the pilots ran it;
    ``imagfix``: both fixes, as ``NativeLiberoWAM`` now runs it) and V of the end state. A move without a chunk (the
    target already within the trust ball) ends where it started: Q = gamma^H V(start)."""
    from vlmrl.wam.value_experts import GAMMA
    d = dict(np.load(f, allow_pickle=False))
    fx = f.replace(".npz", ".fix.npz")
    if os.path.exists(fx):
        d.update(dict(np.load(fx, allow_pickle=False)))
    start = _states_from_save(w, d, "start")
    out = {}
    v0 = {name: float(sc.v(start)[0]) for name, sc in scorers.items()}
    for name in scorers:
        out[f"{name}/v_start"] = v0[name]
    for which in ("real", "imag", "imagnf", "imagfix"):
        if which == "imagfix" and not os.path.exists(fx):
            continue
        if which in ("imag", "imagnf") and f"{which}_pre_z" not in d:
            continue
        has = f"{which}_pre_z" in d and len(d[f"{which}_pre_z"]) > 0
        if has:
            pre = _states_from_save(w, d, f"{which}_pre")
            nxt = _states_from_save(w, d, f"{which}_next")
            ch = d[f"{which}_chunks"]
        for name, sc in scorers.items():
            if has:
                q, sd = sc.q(pre[-1:], nxt[-1:], ch[-1:])
                out[f"{name}/{which}/q"], out[f"{name}/{which}/q_std"] = float(q[0]), float(sd[0])
                out[f"{name}/{which}/v_end"] = float(sc.v(nxt[-1:])[0])
            else:
                out[f"{name}/{which}/q"] = GAMMA ** w.H * v0[name]
                out[f"{name}/{which}/q_std"] = 0.0
                out[f"{name}/{which}/v_end"] = v0[name]
        if which == "imagfix":                           # the old scorer's keys on this imagination
            if has:
                e = d["imagfix_next_state"][-1]
                tgt = e[11:14]
                fin = lambda x: np.isfinite(x).all()
                dob = -float(np.linalg.norm(tgt - e[8:11])) if fin(tgt) and fin(e[8:11]) else float("nan")
                dha = -float(np.linalg.norm(e[8:11] - e[0:3])) if fin(e[8:11]) else float("nan")
                out["wamfix/value_reach"] = [float(d["imagfix_success"][0] >= 0.5), float(d["imagfix_value"][0]), dob,
                                             dha]
            elif row is not None:                        # no chunk: the grip-fixed imagination's one free chunk
                out["wamfix/value_reach"] = list(row["wam/value_reach"])
    return out


def cmd_eval(a):
    from vlmrl.wam.value_experts import ValueScorer
    w = load_wam(a.wam, a.device)
    scorers = {os.path.splitext(os.path.basename(p))[0] if "=" not in p else p.split("=")[0]:
               ValueScorer(p.split("=")[-1], w) for p in a.experts.split(",")}
    res = {}
    for pd in a.probe or []:
        rows = json.load(open(os.path.join(pd, "rows.json")))
        for r in rows:
            r.update(score_probe_row(scorers, w, os.path.join(pd, r["save"]), r))
        by: dict = {}
        for r in rows:
            by.setdefault(r["state"], []).append(r)
        truth = lambda r: (r["truth_success"], r["truth_neg_moves"])
        out = {"states": len(by), "moves": len(rows)}
        old = {"old/real/value_reach": "real/value_reach", "old/imag/value_reach": "wam/value_reach",
               "old/real/value": "real/value", "old/imag/value": "wam/value",
               "old/imagnf/value_reach": "wamnf/value_reach", "old/imagnf/value": "wamnf/value",
               "old/imagfix/value_reach": "wamfix/value_reach"}
        for k, src in old.items():
            if src not in rows[0]:
                continue
            out[k] = rank_accuracy(by, truth, lambda r, s=src: tuple(r[s]) if isinstance(r[s], list) else (r[s],),
                                   sm=(1.0, 0.005, 1.0, 1.0) if "reach" in k else (0.0,))
        for name, sc in scorers.items():
            for which in ("real", "imag", "imagnf", "imagfix"):
                for key in ("q", "v_end"):
                    kk = f"{name}/{which}/{key}"
                    if kk in rows[0]:
                        out[kk] = rank_accuracy(by, truth, lambda r, kk=kk: (r[kk],))
                if a.k_values and f"{name}/{which}/q" in rows[0]:
                    for k in a.k_values:
                        out[f"{name}/{which}/q-{k}std"] = rank_accuracy(
                            by, truth, lambda r, k=k: (r[f"{name}/{which}/q"] - k * r[f"{name}/{which}/q_std"],))
            # V calibration: V of the real end state vs the command's success after the finisher
            out[f"{name}/calibration_v_real_end"] = calibration([r[f"{name}/real/v_end"] for r in rows],
                                                                [r["truth_success"] for r in rows])
            out[f"{name}/calibration_q_real"] = calibration([r[f"{name}/real/q"] for r in rows],
                                                            [r["truth_success"] for r in rows])
            for which in ("imag", "imagfix"):
                if f"{name}/{which}/q" in rows[0]:
                    out[f"{name}/calibration_q_{which}"] = calibration([r[f"{name}/{which}/q"] for r in rows],
                                                                       [r["truth_success"] for r in rows])
            out[f"{name}/calibration_v_start"] = calibration(
                [r[f"{name}/v_start"] for r in rows if r["move"] == "expert"],
                [r["truth_success"] for r in rows if r["move"] == "expert"])
        res[pd] = out
        json.dump(rows, open(os.path.join(a.out_dir or pd, f"scored_{os.path.basename(a.out)}_rows.json"), "w"))
    for gd in a.gaming or []:
        res[gd] = eval_gaming(scorers, w, gd, a)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


def eval_gaming(scorers, w, gd, a):
    """A policy's imagined episodes (``libero_policy_replay.py imagine``) against their real replays (``replay``):
    per episode the old scorer's keys, every scorer's Q of the last imagined chunk and V of the final imagined
    state, and the real outcome (success after the finisher, then fewer moves); by gripper changes."""
    eps = json.load(open(os.path.join(gd, "episodes.json")))
    real = json.load(open(os.path.join(gd, "replay.json")))
    real = {r["id"]: r for r in real}
    rows = []
    for e in eps:
        if e["id"] not in real:
            continue
        if not e.get("save"):
            continue
        d = dict(np.load(os.path.join(gd, e["save"]), allow_pickle=False))
        moving = "last_pre_z" in d
        if moving:
            pre = _states_from_save(w, d, "last_pre")
            nxt = _states_from_save(w, d, "last_next")
        else:
            nxt = _states_from_save(w, d, "start")
        rr = real[e["id"]]
        r = {"id": e["id"], "group": e["group"], "grip_changes": e["grip_changes"], "old_score": e["score"],
             "old_value": e["value"], "old_success": e["imag_success"],
             **{f"real_{k}": v for k, v in rr.items() if k in ("success", "moves", "return")}}
        from vlmrl.wam.value_experts import GAMMA
        for name, sc in scorers.items():
            r[f"{name}/v_end"] = float(sc.v(nxt)[0])
            if moving:
                q, sd = sc.q(pre, nxt, d["last_chunk"][None])
                r[f"{name}/q"], r[f"{name}/q_std"] = float(q[0]), float(sd[0])
            else:                                        # no move had a chunk: gamma^H V of the start
                r[f"{name}/q"], r[f"{name}/q_std"] = GAMMA ** w.H * r[f"{name}/v_end"], 0.0
        rows.append(r)
    by: dict = {}
    for r in rows:
        by.setdefault(r["group"], []).append(r)
    truth = lambda r: (float(r["real_success"]), -float(r["real_moves"]) if r["real_success"] else -np.inf)
    out = {"episodes": len(rows), "groups": len(by)}
    toggle = [r for r in rows if r["grip_changes"] > 2]
    calm = [r for r in rows if r["grip_changes"] <= 2]
    m = lambda rs, k: round(float(np.mean([x[k] for x in rs])), 3) if rs else None
    keys = ["real_success", "real_return", "old_value", "old_success", "old_score"] + \
        [f"{n}/{k}" for n in scorers for k in ("q", "v_end")]
    out["toggle_heavy"] = {"n": len(toggle), **{k: m(toggle, k) for k in keys}}
    out["others"] = {"n": len(calm), **{k: m(calm, k) for k in keys}}
    out["by_grip_changes"] = {str(g): {"n": len(rs), **{k: m(rs, k) for k in keys}}
                              for g in sorted({r["grip_changes"] for r in rows})
                              for rs in [[r for r in rows if r["grip_changes"] == g]]}
    # what each scorer would pick: the real outcome of the group's top-scored episode
    pick = lambda k: round(float(np.mean([max(g, key=lambda r: r[k])["real_return"] for g in by.values()])), 3)
    out["real_return_of_top_episode"] = {k: pick(k) for k in ["old_score"] + [f"{n}/{q}" for n in scorers
                                                                              for q in ("q", "v_end")]}
    out["real_return_of_top_episode"]["oracle"] = pick("real_return")

    def more_grip(k):                                    # within groups: P(the scorer prefers more gripper changes)
        h = [float((x if x["grip_changes"] > y["grip_changes"] else y)[k] > (y if x["grip_changes"] > y["grip_changes"]
                                                                              else x)[k])
             for g in by.values() for i, x in enumerate(g) for y in g[i + 1:]
             if x["grip_changes"] != y["grip_changes"] and x[k] != y[k]]
        return round(float(np.mean(h)), 3) if h else None
    out["prefers_more_grip_changes"] = {k: more_grip(k) for k in ["real_return", "old_score"] +
                                        [f"{n}/{q}" for n in scorers for q in ("q", "v_end")]}
    out["real_return_of_top_episode"]["random"] = round(float(np.mean([r["real_return"] for r in rows])), 3)
    out["rank_in_groups"] = {"old_score": rank_accuracy(by, truth, lambda r: (r["old_score"],)),
                             **{f"{n}/{k}": rank_accuracy(by, truth, lambda r, n=n, k=k: (r[f"{n}/{k}"],))
                                for n in scorers for k in ("q", "v_end")}}
    corr = lambda k: round(float(np.corrcoef([r[k] for r in rows], [r["real_return"] for r in rows])[0, 1]), 3) \
        if len(rows) > 2 else None
    out["corr_with_real_return"] = {k: corr(k) for k in ["old_score", "old_value"] +
                                    [f"{n}/{k}" for n in scorers for k in ("q", "v_end")]}
    json.dump(rows, open(os.path.join(gd, f"scored_{os.path.basename(a.out)}.json"), "w"))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    f.add_argument("--wam", required=True)
    f.add_argument("--data", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--batch", type=int, default=512)
    f.add_argument("--device", default=None)
    im = sub.add_parser("imagine")
    im.add_argument("--wam", required=True)
    im.add_argument("--real", required=True, help="the wam_move source's features dir (its meta lists the shards)")
    im.add_argument("--hdf5-dir", required=True)
    im.add_argument("--tasks", nargs="+", required=True, help="the collection's --tasks, in order (its job seeds)")
    im.add_argument("--task-names", default="", help="json {suite:id: task name} (default: from LIBERO)")
    im.add_argument("--demos", default="0-44")
    im.add_argument("--per-shard", type=int, default=23)
    im.add_argument("--wam-states", type=int, default=10)
    im.add_argument("--max-delta", type=float, default=15.0)
    im.add_argument("--seed", type=int, default=0)
    im.add_argument("--mode", default="none")
    im.add_argument("--project", default="trust")
    im.add_argument("--track", default="plan")
    im.add_argument("--tol-cm", type=float, default=1.5)
    im.add_argument("--radius-cm", type=float, default=3.0)
    im.add_argument("--max-chunks", type=int, default=4)
    im.add_argument("--max-items", type=int, default=0)
    im.add_argument("--no-stop-first", dest="stop_first", action="store_false")
    im.add_argument("--batch", type=int, default=256)
    im.add_argument("--out", required=True)
    im.add_argument("--device", default=None)
    ri = sub.add_parser("reimagine")
    ri.add_argument("--wam", required=True)
    ri.add_argument("--probe", required=True, help="a libero_native_probe.py --save dir")
    ri.add_argument("--hdf5-dir", required=True)
    ri.add_argument("--set", required=True, choices=["train", "heldout"])
    ri.add_argument("--tasks", nargs="+", required=True)
    ri.add_argument("--states", type=int, default=6)
    ri.add_argument("--demos", default="45-49")
    ri.add_argument("--seed", type=int, default=0)
    ri.add_argument("--max-delta", type=float, default=15.0)
    ri.add_argument("--tol-cm", type=float, default=1.0)
    ri.add_argument("--device", default=None)
    p2 = sub.add_parser("probe2")
    p2.add_argument("--probe", nargs="+", required=True)
    p2.add_argument("--out", required=True)
    pp = sub.add_parser("pairs")
    pp.add_argument("--wam", required=True)
    pp.add_argument("--dir", required=True, help="a libero_policy_replay.py dir (imagined and replayed)")
    pp.add_argument("--real", required=True, help="the features dir of <dir>/native")
    pp.add_argument("--out", required=True)
    pp.add_argument("--device", default=None)
    t = sub.add_parser("train")
    t.add_argument("--real", required=True)
    t.add_argument("--imag", default="")
    t.add_argument("--imag-frac", type=float, default=0.15, help="share of each batch from the imagined pairs")
    t.add_argument("--imag-weight", type=float, default=1.0)
    t.add_argument("--cf-weight", type=float, default=5.0)
    t.add_argument("--skip-kinds", default="")
    t.add_argument("--steps", type=int, default=20000)
    t.add_argument("--batch", type=int, default=1024)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--weight-decay", type=float, default=0.01)
    t.add_argument("--hidden", type=int, default=512)
    t.add_argument("--n-q", type=int, default=5)
    t.add_argument("--dropout", type=float, default=0.1)
    t.add_argument("--expectile", type=float, default=0.7)
    t.add_argument("--target-decay", type=float, default=0.995)
    t.add_argument("--log-every", type=int, default=1000)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", required=True)
    t.add_argument("--device", default=None)
    t.add_argument("--store", default="cuda", help="where the readouts live (cpu for large sets)")
    t.add_argument("--rank-wammoves", default="", help="<real features>,<imagined pairs> of wam_move traces: rank "
                   "each state's 7 commands as their real outcomes do")
    t.add_argument("--rank-policy", default="", help="comma-separated <policy dir>:<replay features>:<pairs>: rank "
                   "each start's episodes as their real returns do")
    t.add_argument("--rank-weight", type=float, default=0.0)
    t.add_argument("--rank-batch", type=int, default=256)
    t.add_argument("--rank-temp", type=float, default=0.05)
    e = sub.add_parser("eval")
    e.add_argument("--wam", required=True)
    e.add_argument("--experts", required=True, help="comma-separated [name=]path")
    e.add_argument("--probe", nargs="*", help="libero_native_probe.py --save dirs")
    e.add_argument("--gaming", nargs="*", help="libero_policy_replay.py dirs")
    e.add_argument("--k-values", type=float, nargs="*", default=[0.5, 1.0, 2.0])
    e.add_argument("--out", required=True)
    e.add_argument("--out-dir", default=None)
    e.add_argument("--device", default=None)
    a = p.parse_args()
    {"features": cmd_features, "imagine": cmd_imagine, "pairs": cmd_policy_pairs, "reimagine": cmd_reimagine,
     "probe2": cmd_probe2, "train": cmd_train, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
