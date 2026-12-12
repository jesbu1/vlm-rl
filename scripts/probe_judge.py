"""How well does a VLM judge (``rewards.VLMJudgePreference``, the ``pref_vlm_judge`` reward) rank final frames?

Pairs of recorded episodes of the same task (WAM episode shards, ``vlmrl.wam.data``): one that succeeded and one that
did not. The judge sees each pair's final frames in both orders, like ``preference_reward``; a pair counts as right
when the averaged preference favours the successful episode (a tie counts half). ``--wam``: also judge the frames a WAM
imagines for the same episodes (open loop from the first frame, driven by the recorded moves), the frames the judge
sees during VLM-RL through the WAM.

    vllm serve Qwen/Qwen3.5-4B --port 8000 &
    python scripts/probe_judge.py --data 'data/wam/train/*_s1000.npz' --tasks ML10 --model Qwen/Qwen3.5-4B \
        --vllm_url http://localhost:8000 --pairs 200 --wam runs/wam/ml10/wam.pt --out runs/probe_judge/q35_4b
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vlmrl.rewards import VLMJudgePreference  # noqa: E402
from vlmrl.wam.data import load_episodes, resolve_tasks  # noqa: E402


def episode_pairs(data, n_pairs: int, rng) -> list[tuple[int, int, str]]:
    """(successful episode, failed episode, task) pairs of the same task, spread evenly over the tasks."""
    ep = data.steps["episode"]
    succ = np.zeros(data.n_episodes, bool)
    np.logical_or.at(succ, ep, data.steps["success"])
    by_task = defaultdict(lambda: ([], []))
    for e, name in enumerate(data.eps["env_name"]):
        by_task[str(name)][0 if succ[e] else 1].append(e)
    tasks = sorted(t for t, (s, f) in by_task.items() if s and f)
    out = []
    for i in range(n_pairs):
        t = tasks[i % len(tasks)]
        s, f = by_task[t]
        out.append((int(rng.choice(s)), int(rng.choice(f)), t))
    return out


def real_finals(data, eps) -> dict[int, np.ndarray]:
    ep = data.steps["episode"]
    return {e: data.steps["image"][np.nonzero(ep == e)[0][-1]] for e in set(eps)}


def wam_finals(data, eps, checkpoint: str, sample_steps: int) -> dict[int, np.ndarray]:
    """The final frame a WAM imagines for each episode: from its first observation, with its recorded moves."""
    from vlmrl.wam.adapter import MetaWorldWAM
    wam = MetaWorldWAM(checkpoint, sample_steps=sample_steps)
    eps = sorted(set(eps))
    ep = data.steps["episode"]
    rows = [np.nonzero(ep == e)[0] for e in eps]
    states = wam.init(data.start_states([r[0] for r in rows]))
    frames = [s["frame"] for s in states]
    for t in range(max(len(r) for r in rows) - 1):
        live = [i for i, r in enumerate(rows) if t < len(r) - 1]
        acts = np.stack([data.steps["action"][rows[i][t]] for i in live])
        nxt, fr, _ = wam.step([states[i] for i in live], acts)
        for j, i in enumerate(live):
            states[i], frames[i] = nxt[j], fr[j]
    return dict(zip(eps, frames))


def traj(frame, task: str):
    """The fields ``VLMJudgePreference`` reads: the start state's task and the last turn's frame."""
    return SimpleNamespace(start_state={"env_name": task},
                           turns=[SimpleNamespace(result=SimpleNamespace(obs=SimpleNamespace(image=frame)))])


def judge(pref: VLMJudgePreference, pairs, finals) -> dict:
    ab = [(traj(finals[s], t), traj(finals[f], t)) for s, f, t in pairs]
    fwd = pref.compare(ab)                                   # P(A = the success wins)
    rev = pref.compare([(b, a) for a, b in ab])              # P(A = the failure wins)
    p = (fwd + (1 - rev)) / 2
    per_task = defaultdict(list)
    for (_, _, t), x in zip(pairs, p):
        per_task[t].append(x)
    acc = lambda xs: float(np.mean([1.0 if x > 0.5 else 0.5 if x == 0.5 else 0.0 for x in xs]))
    return {"accuracy": acc(p), "mean_pref_success": float(np.mean(p)),
            "tie_rate": float(np.mean(p == 0.5)), "says_A_rate": float(np.mean(np.r_[fwd, rev] == 1.0)),
            "both_orders_agree": float(np.mean(fwd != rev)),
            "per_task": {t: round(acc(v), 3) for t, v in sorted(per_task.items())}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="episode shards (globs, comma-separated; s3:// globs are fetched)")
    ap.add_argument("--tasks", default="ML10", help="task classes (vlmrl.wam.data.resolve_tasks)")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--vllm_url", default="http://localhost:8000")
    ap.add_argument("--pairs", type=int, default=200)
    ap.add_argument("--thinking", action="store_true", help="let the judge think (enable_thinking; longer replies)")
    ap.add_argument("--max_new_tokens", type=int, default=16)
    ap.add_argument("--wam", default="", help="also judge frames this WAM checkpoint imagines")
    ap.add_argument("--sample_steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/probe_judge")
    a = ap.parse_args()
    import glob

    from vlmrl.remote import local_copy
    from vlmrl.vllm_client import VLLMServerGenerator
    paths = [p for g in a.data.split(",") for p in sorted(glob.glob(local_copy(g.strip())))]
    data = load_episodes(paths).select(resolve_tasks(a.tasks))
    pairs = episode_pairs(data, a.pairs, np.random.default_rng(a.seed))
    gen = VLLMServerGenerator(a.vllm_url, a.model, os.path.join(a.out, "unused_adapters"),
                              chat_template_kwargs={"enable_thinking": bool(a.thinking)})
    pref = VLMJudgePreference(use="base", max_new_tokens=a.max_new_tokens, thinking=a.thinking)
    pref.bind(generator=gen)
    eps = [e for s, f, _ in pairs for e in (s, f)]
    res = {"model": a.model, "thinking": a.thinking, "pairs": len(pairs), "tasks": a.tasks, "data": a.data,
           "real": judge(pref, pairs, real_finals(data, eps))}
    print("real frames:", json.dumps(res["real"]), flush=True)
    if a.wam:
        res["wam"] = judge(pref, pairs, wam_finals(data, eps, local_copy(a.wam), a.sample_steps))
        res["wam_checkpoint"] = a.wam
        print("WAM frames:", json.dumps(res["wam"]), flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
