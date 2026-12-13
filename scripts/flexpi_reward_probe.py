"""Which rewards rank imagined LIBERO rollouts right? The reward check before offline VLM-RL through the action-
conditioned Flex-π (``vlmrl.flexpi.wam``).

Episodes: ``scripts/flexpi_collect.py``'s recordings of the training tasks; pairs of the same task, one succeeded and
one did not. Each reward scores the recorded final frame (``real``) and what the fine-tuned Flex-π imagines for the
same episode (``wam``: open loop from the first frame, driven by the recorded actions in 32-step chunks, as
``ImaginedLibero.advance`` does for the VLM's moves). A pair counts as right when the succeeded episode scores higher (a
tie counts half).

* ``imagine`` (Flex-π's environment): ``goal_sim``, the DINOv3 cosine similarity of the final frame to the task's
  dataset final frames (all successful). Also ``action_align``'s reference at imagined states, Flex-π's own move (its
  free chunk's hand displacement): at real states of the demonstration-waypoint (``clean``) episodes, how close it is
  to the recorded next 32 steps' displacement, against the displacement of a random other window. Saves the episodes'
  first and final frames (``frames.npz``) for the judges.
* ``judge`` (this repo's environment, a vLLM server): VLM judges (``scripts/probe_judge.py``'s: ab, rlvlmf, ...) on the
  two final frames (upright agentview), both orders averaged.

    python scripts/flexpi_reward_probe.py imagine $FP --adapter wm_lora.pt --data <episodes> \\
        --dataset <flex-pi/libero_mujoco3.3.2_depth> --out runs/reward_probe
    python scripts/flexpi_reward_probe.py judge --out runs/reward_probe --vllm_url http://localhost:8000 --judges ab,rlvlmf
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

H = 32                                     # steps per chunk (frames at stride 4)


def episode_pairs(meta: list[dict], n_pairs: int, rng) -> list[tuple[int, int, str]]:
    """(succeeded, failed, task) index pairs of the same task, the tasks in turn."""
    by_task = defaultdict(lambda: ([], []))
    for i, m in enumerate(meta):
        by_task[m["task"]][0 if m["success"] else 1].append(i)
    tasks = sorted(t for t, (s, f) in by_task.items() if s and f)
    out = []
    for i in range(n_pairs if tasks else 0):
        t = tasks[i % len(tasks)]
        s, f = by_task[t]
        out.append((int(rng.choice(s)), int(rng.choice(f)), t))
    return out


def accuracy(score: dict, pairs) -> dict:
    """How often the succeeded episode of a pair scores higher (a tie counts half), overall and per task."""
    hit = lambda s, f: 1.0 if score[s] > score[f] else 0.5 if score[s] == score[f] else 0.0
    per = defaultdict(list)
    for s, f, t in pairs:
        per[t].append(hit(s, f))
    return {"accuracy": float(np.mean([x for v in per.values() for x in v])),
            "per_task": {t: round(float(np.mean(v)), 3) for t, v in sorted(per.items())}}


def upright(frame: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(frame[:, ::-1])               # dataset orientation -> the VLM's view


def obs_at(d, f: int) -> dict:
    return {"agent": d["agentview"][f], "wrist": d["wrist"][f], "state": d["state"][f],
            "depth_a": d["depth_agentview"][f], "depth_w": d["depth_wrist"][f]}


def imagine(a):
    from vlmrl.flexpi import data as D
    from vlmrl.flexpi.runtime import FlexPi
    from vlmrl.flexpi.server import VLM_TO_WORLD
    from vlmrl.flexpi.steer import GAIN
    from vlmrl.flexpi.wam import ImaginedLibero
    rng = np.random.default_rng(a.seed)
    paths = sorted(glob.glob(os.path.join(a.data, "*.npz")))
    meta = []
    for p in paths:
        with np.load(p) as d:
            meta.append({"path": p, "kind": str(d["kind"]), "suite": str(d["suite"]), "task_id": int(d["task_id"]),
                         "instruction": str(d["instruction"]), "success": bool(d["success"].any()),
                         "task": f"{d['suite']}:{int(d['task_id'])}"})
    pairs = episode_pairs(meta, a.pairs, rng)
    eps = sorted({e for s, f, _ in pairs for e in (s, f)})
    print(f"{len(meta)} episodes, {sum(m['success'] for m in meta)} succeeded; {len(pairs)} pairs over "
          f"{len({t for *_, t in pairs})} tasks, {len(eps)} episodes", flush=True)
    fp = FlexPi(a.repo, a.ckpt, intrinsics=a.intrinsics, adapter=a.adapter or None)
    w = ImaginedLibero(fp, a.dataset)
    tidx = {}
    for m in meta:
        key = (m["suite"], m["instruction"])
        if key not in tidx:
            tidx[key] = D.task_index(a.dataset, *key)
        m["task_index"] = tidx[key]
    res = {"pairs": len(pairs), "episodes": len(eps), "adapter": a.adapter or None, "results": {}}
    os.makedirs(a.out, exist_ok=True)

    def record(key, r):
        res["results"][key] = r
        print(key, {k: v for k, v in r.items() if k != "per_task"}, flush=True)
        json.dump(res, open(os.path.join(a.out, "imagine.json"), "w"), indent=1)

    # real final frames, and the open-loop imagination of each episode
    real, wam, first = {}, {}, {}
    gs_real, gs_wam = {}, {}
    t0 = time.time()
    for b in range(0, len(eps), a.batch):
        batch = eps[b:b + a.batch]
        ds = {e: dict(np.load(meta[e]["path"])) for e in batch}
        for e in batch:
            d, m = ds[e], meta[e]
            first[e], real[e] = upright(d["agentview"][0]), upright(d["agentview"][-1])
            gs_real[e] = float(w.goal_sim([obs_at(d, len(d["frame_t"]) - 1)], m["suite"], m["task_index"])[0])
        sids = {e: w.start(meta[e]["suite"], meta[e]["task_index"], meta[e]["instruction"], **obs_at(ds[e], 0))
                for e in batch}
        n_act = {e: int(ds[e]["frame_t"][-1]) for e in batch}          # the actions up to the last recorded frame
        for c in range(0, max(n_act.values()), H):
            live = [e for e in batch if c < n_act[e]]
            chunks, k, grip = [], [], []
            for e in live:
                ch = ds[e]["action"][c:min(c + H, n_act[e])]
                k.append(int(np.ceil(len(ch) / 4)))
                ch = np.concatenate([ch, np.repeat(ch[-1:] * [0, 0, 0, 0, 0, 0, 1], H - len(ch), 0)])
                chunks.append(ch)
                grip.append(1.0 if ch[len(ch) - 1, 6] > 0 else -1.0)
            w.advance([sids[e] for e in live], np.stack(chunks), np.array(grip), np.array(k))
        for e in batch:
            s = w.slots.pop(sids[e])
            wam[e], gs_wam[e] = upright(s["agent"]), s["goal_sim"]
        print(f"imagined {b + len(batch)}/{len(eps)} episodes, {time.time() - t0:.0f}s", flush=True)
    record("success/real/goal_sim", accuracy(gs_real, pairs))
    record("success/wam/goal_sim", accuracy(gs_wam, pairs))
    np.savez_compressed(os.path.join(a.out, "frames.npz"), episodes=np.array(eps), first=np.stack([first[e] for e in eps]),
                        real=np.stack([real[e] for e in eps]), wam=np.stack([wam[e] for e in eps]),
                        goal_sim_real=np.array([gs_real[e] for e in eps]), goal_sim_wam=np.array([gs_wam[e] for e in eps]),
                        success=np.array([meta[e]["success"] for e in eps]),
                        task=np.array([meta[e]["task"] for e in eps]),
                        instruction=np.array([meta[e]["instruction"] for e in eps]),
                        pairs=np.array([(s, f) for s, f, _ in pairs]), pair_task=np.array([t for *_, t in pairs]))

    # action_align's reference: Flex-π's own move at real states of the clean episodes
    clean = [i for i, m in enumerate(meta) if m["kind"] == "clean"]
    wins = []
    for i in rng.choice(clean, size=min(a.windows, len(clean)), replace=True):
        with np.load(meta[i]["path"]) as d:
            ft = d["frame_t"]
            ok = [f for f in range(len(ft) - H // 4) if ft[f + H // 4] == ft[f] + H]
            if not ok:
                continue
            f = int(rng.choice(ok))
            rec = VLM_TO_WORLD.T @ (d["state"][f + H // 4, :3] - d["state"][f, :3]) * 100.0
            grip = float(np.sign(d["action"][ft[f] + H - 1, 6]))
            wins.append((obs_at({k: d[k] for k in d.files}, f), meta[i]["instruction"], rec, grip))
    pred, pgrip = [], []
    for b in range(0, len(wins), 16):
        ws = wins[b:b + 16]
        ch = fp.chunks([fp.inputs_from_frames(o["agent"], o["wrist"], o["state"], o["depth_a"], o["depth_w"])
                        for o, *_ in ws], [fp.prompt(t) for _, t, *_ in ws])
        pred += [VLM_TO_WORLD.T @ (c[:, :3] * GAIN).sum(0) * 100.0 for c in ch]
        pgrip += [float(np.sign(c[-1, 6])) for c in ch]
    rec, rgrip = np.stack([x[2] for x in wins]), np.array([x[3] for x in wins])
    pred, pgrip = np.stack(pred), np.array(pgrip)
    other = rng.permutation(len(wins))

    def align(r, g):
        dist = np.linalg.norm(np.clip(pred, -10, 10) - np.clip(r, -10, 10), axis=1)
        score = 0.75 * np.exp(-0.5 * (dist / 2.0) ** 2) + 0.25 * (pgrip == g)
        cos = (pred * r).sum(1) / np.maximum(np.linalg.norm(pred, axis=1) * np.linalg.norm(r, axis=1), 1e-6)
        return {"action_align": float(score.mean()), "distance_cm": float(dist.mean()), "cosine": float(cos.mean()),
                "same_grip": float((pgrip == g).mean())}

    record("action_align/flexpi_vs_recorded", {"windows": len(wins), "recorded_move_cm": float(np.linalg.norm(
        rec, axis=1).mean()), "own": align(rec, rgrip), "other_window": align(rec[other], rgrip[other])})


def judge(a):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from probe_judge import rank, vlm_judge

    from vlmrl.vllm_client import VLLMServerGenerator
    d = np.load(os.path.join(a.out, "frames.npz"))
    eps = [int(e) for e in d["episodes"]]
    pairs = [(int(s), int(f), str(t)) for (s, f), t in zip(d["pairs"], d["pair_task"])]
    episodes = {cond: {e: {"frames": [d["first"][i], d[cond][i]], "success": bool(d["success"][i]),
                           "instruction": str(d["instruction"][i])} for i, e in enumerate(eps)}
                for cond in ("real", "wam")}
    gen = VLLMServerGenerator(a.vllm_url, a.model, os.path.join(a.out, "unused_adapters"),
                              chat_template_kwargs={"enable_thinking": False}, request_timeout=1800.0)
    path = os.path.join(a.out, "judge.json")
    res = json.load(open(path)) if os.path.exists(path) else {"model": a.model, "results": {}}
    for name in [j for j in a.judges.split(",") if j]:
        jd = vlm_judge(name, a.max_new_tokens)
        jd.bind(generator=gen)
        for cond, ep in episodes.items():
            r = rank(jd, pairs, ep)
            res["results"][f"success/{cond}/{name}"] = r
            print(f"success/{cond}/{name}: accuracy {r['accuracy']:.3f} ties {r['tie_rate']:.2f} ({r['seconds']}s)",
                  flush=True)
            json.dump(res, open(path, "w"), indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("imagine")
    q.add_argument("--repo", required=True)
    q.add_argument("--ckpt", required=True)
    q.add_argument("--intrinsics", required=True)
    q.add_argument("--adapter", default="", help="the world-model LoRA (scripts/flexpi_wm_train.py)")
    q.add_argument("--data", required=True, help="scripts/flexpi_collect.py's episodes")
    q.add_argument("--dataset", required=True, help="Flex-π's LIBERO dataset (the tasks' successful final frames)")
    q.add_argument("--pairs", type=int, default=60)
    q.add_argument("--windows", type=int, default=128, help="action_align: states of clean episodes")
    q.add_argument("--batch", type=int, default=8, help="episodes imagined together")
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--out", required=True)
    j = sub.add_parser("judge")
    j.add_argument("--out", required=True, help="the imagine step's output directory")
    j.add_argument("--model", default="Qwen/Qwen3.5-4B")
    j.add_argument("--vllm_url", default="http://localhost:8000")
    j.add_argument("--judges", default="ab,rlvlmf")
    j.add_argument("--max_new_tokens", type=int, default=16)
    a = p.parse_args()
    imagine(a) if a.cmd == "imagine" else judge(a)


if __name__ == "__main__":
    main()
