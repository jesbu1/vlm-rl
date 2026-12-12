"""How well do the rewards for imagined rollouts rank them? A VLM judge (``rewards.VLMJudgePreference``, the
``pref_vlm_judge`` reward) on final frames, and state rules (``pref_wam_obj``: the WAM's success head, then its
predicted object-to-goal distance).

Pairs of recorded episodes of the same task (WAM episode shards, ``vlmrl.wam.data``): one that succeeded and one that
did not. Each preference sees a pair in both orders, like ``preference_reward``; a pair counts as right when the
averaged preference favours the successful episode (a tie counts half). ``real``: the recorded final frames (and, for
the object-to-goal rule, the true final state). ``--wam``: what a WAM imagines for the same episodes (open loop from the
first frame, driven by the recorded moves), which is what the rewards see during VLM-RL through the WAM.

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


def _final(data, rows) -> dict:
    """The recorded episode's final frame and state (ground truth)."""
    last = rows[-1]
    return {"image": data.steps["image"][last], "object_offset": data.steps["object_offset"][last],
            "goal_offset": data.steps["goal_offset"][last], "success": bool(data.steps["success"][rows].any()),
            "success_prob": float(data.steps["success"][rows].any())}


def real_finals(data, eps) -> dict[int, dict]:
    ep = data.steps["episode"]
    return {e: _final(data, np.nonzero(ep == e)[0]) for e in set(eps)}


def wam_finals(data, eps, checkpoint: str, sample_steps: int) -> dict[int, dict]:
    """What a WAM imagines for each episode, from its first observation with its recorded moves: the final frame,
    the predicted object / goal offsets, success (the head ever >= 0.5) and the highest success probability."""
    from vlmrl.wam.adapter import MetaWorldWAM
    wam = MetaWorldWAM(checkpoint, sample_steps=sample_steps)
    eps = sorted(set(eps))
    ep = data.steps["episode"]
    rows = [np.nonzero(ep == e)[0] for e in eps]
    starts = data.start_states([r[0] for r in rows])
    states = wam.init(starts)
    out = [{"image": s["image"], "object_offset": s["object_offset"], "goal_offset": s["goal_offset"],
            "success": False, "success_prob": 0.0} for s in starts]
    for t in range(max(len(r) for r in rows) - 1):
        live = [i for i, r in enumerate(rows) if t < len(r) - 1]
        acts = np.stack([data.steps["action"][rows[i][t]] for i in live])
        nxt, fr, ex = wam.step([states[i] for i in live], acts)
        for j, i in enumerate(live):
            states[i] = nxt[j]
            p = float(ex["success_prob"][j])
            out[i].update(image=fr[j], object_offset=ex["object_offset"][j], goal_offset=ex["goal_offset"][j],
                          success=out[i]["success"] or p >= 0.5, success_prob=max(out[i]["success_prob"], p))
    return dict(zip(eps, out))


def traj(final: dict, task: str):
    """The fields the preferences read: the task, the final observation (frame, offsets), success and the success
    probability."""
    g = final.get("goal_offset")
    g = None if g is None or not np.isfinite(np.asarray(g, float)).all() else g
    obs = SimpleNamespace(image=final["image"], extras={"object_offset": final["object_offset"], "goal_offset": g})
    res = SimpleNamespace(obs=obs, info={"success_prob": final["success_prob"]})
    return SimpleNamespace(start_state={"env_name": task}, turns=[SimpleNamespace(result=res)],
                           success=final["success"], end_reason="max_turns")


def rank(pref, pairs, finals) -> dict:
    """How often ``pref`` (both orders averaged) prefers the successful episode of each pair; a tie counts half."""
    ab = [(traj(finals[s], t), traj(finals[f], t)) for s, f, t in pairs]
    fwd = np.asarray(pref.compare(ab), float)                # P(A = the success wins)
    rev = np.asarray(pref.compare([(b, a) for a, b in ab]), float)
    p = (fwd + (1 - rev)) / 2
    per_task = defaultdict(list)
    for (_, _, t), x in zip(pairs, p):
        per_task[t].append(x)
    acc = lambda xs: float(np.mean([1.0 if x > 0.5 else 0.5 if x == 0.5 else 0.0 for x in xs]))
    return {"accuracy": acc(p), "mean_pref_success": float(np.mean(p)), "tie_rate": float(np.mean(p == 0.5)),
            "says_A_rate": float(np.mean(np.r_[fwd, rev] == 1.0)),
            "per_task": {t: round(acc(v), 3) for t, v in sorted(per_task.items())}}


def state_rules() -> dict:
    """Preferences from (predicted) state instead of a VLM: ``pref_wam_obj``'s rule and its parts."""
    from vlmrl.rewards import LexPreference, _obj_to_goal, wam_object_first
    obj = lambda t: float("nan") if _obj_to_goal(t) is None else -_obj_to_goal(t)
    return {"pref_wam_obj": wam_object_first(),
            "success_head": LexPreference([(lambda t: float(t.success), 0.5)]),
            "object_to_goal": LexPreference([(obj, 1.0)])}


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
    ap.add_argument("--no_vlm", action="store_true", help="only the state rules (no judge server needed)")
    ap.add_argument("--out", default="runs/probe_judge")
    a = ap.parse_args()
    import glob

    from vlmrl.remote import local_copy
    paths = [p for g in a.data.split(",") for p in sorted(glob.glob(local_copy(g.strip())))]
    data = load_episodes(paths).select(resolve_tasks(a.tasks))
    pairs = episode_pairs(data, a.pairs, np.random.default_rng(a.seed))
    eps = [e for s, f, _ in pairs for e in (s, f)]
    finals = {"real": real_finals(data, eps)}
    if a.wam:
        finals["wam"] = wam_finals(data, eps, local_copy(a.wam), a.sample_steps)
    res = {"model": None if a.no_vlm else a.model, "thinking": a.thinking, "pairs": len(pairs), "tasks": a.tasks,
           "data": a.data, "wam_checkpoint": a.wam or None}
    rules = state_rules()
    res["real_object_to_goal"] = rank(rules["object_to_goal"], pairs, finals["real"])   # ground-truth state
    if a.wam:
        for k, r in rules.items():
            res[f"wam_{k}"] = rank(r, pairs, finals["wam"])
    if not a.no_vlm:
        from vlmrl.vllm_client import VLLMServerGenerator
        gen = VLLMServerGenerator(a.vllm_url, a.model, os.path.join(a.out, "unused_adapters"),
                                  chat_template_kwargs={"enable_thinking": bool(a.thinking)})
        pref = VLMJudgePreference(use="base", max_new_tokens=a.max_new_tokens, thinking=a.thinking)
        pref.bind(generator=gen)
        for k, f in finals.items():
            res[f"{k}_vlm_judge"] = rank(pref, pairs, f)
    for k, v in res.items():
        if isinstance(v, dict):
            print(f"{k}: accuracy {v['accuracy']:.3f} ties {v['tie_rate']:.2f}  {v['per_task']}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
