"""How well do the rewards for imagined rollouts rank them? VLM judges in several formats, and state rules.

Judges (``--judges``, comma-separated):
* ``ab``: ``rewards.VLMJudgePreference`` (the ``pref_vlm_judge`` reward): the two final frames, "A or B?".
* ``rlvlmf`` / ``rlvlmf1``: RL-VLM-F's two-stage (analyze, then label 0 / 1 / -1) and one-stage prompts on the two
  final frames (``vlmrl.judges.RLVLMFPreference``).
* ``dna`` / ``decompose`` / ``naive``: D&A's progress over the whole episode (``vlmrl.judges.DnAProgress``): describe
  the frames without the task (``dna``: after grounding the objects), then score progress from the descriptions;
  ``naive`` scores the frames directly. The final frame's progress decides a pair.
State rules (always, no server needed): ``pref_wam_obj`` (the WAM's success head, then its predicted object-to-goal
distance), the success head alone, the object-to-goal distance alone.

Pairs of recorded episodes of the same task (WAM episode shards, ``vlmrl.wam.data``), the better one first:
* ``success`` (``--pair_kinds``): one episode succeeded, the other did not;
* ``progress``: both failed, and one ended with the task object at least ``--min_gap`` cm closer to its goal (true
  state; reach excluded: its object is not what moves), the comparisons GRPO groups mostly contain;
* ``onestep`` (needs ``--wam``): one imagined move from a recorded state, the scripted expert's against a random move
  (the expert's taken as better): the comparisons of one-move episodes (``env_kwargs.max_turns=1``).
Each preference sees a pair in both orders, like ``preference_reward``; a pair counts as right when the averaged
preference favours the better episode (a tie counts half). ``real``: the recorded episodes. ``--wam``: what the WAM
imagines for the same episodes (open loop from the first frame, driven by the recorded moves), which is what the rewards
see during VLM-RL through the WAM.

    vllm serve Qwen/Qwen3.5-4B --port 8000 &
    python scripts/probe_judge.py --data 'data/wam/train/*_s1000.npz' --tasks ML10 --model Qwen/Qwen3.5-4B \
        --vllm_url http://localhost:8000 --judges ab,rlvlmf,decompose --pair_kinds success,progress \
        --wam runs/wam/ml10/wam.pt --out runs/probe_judge/q35_4b
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vlmrl.wam.data import load_episodes, resolve_tasks  # noqa: E402


def _dist(obj, goal) -> float:
    d = np.asarray(goal, float)[:3] - np.asarray(obj, float)[:3]
    return float(np.linalg.norm(d)) if np.isfinite(d).all() else float("nan")


def episode_pairs(data, n_pairs: int, kind: str, rng, min_gap: float = 5.0) -> list[tuple[int, int, str]]:
    """(better episode, worse episode, task) pairs of the same task, spread evenly over the tasks."""
    ep = data.steps["episode"]
    succ = np.zeros(data.n_episodes, bool)
    np.logical_or.at(succ, ep, data.steps["success"])
    last = np.r_[np.nonzero(ep[1:] != ep[:-1])[0], len(ep) - 1]           # each episode's last row
    dist = np.array([_dist(data.steps["object_offset"][r], data.steps["goal_offset"][r]) for r in last])
    by_task = defaultdict(list)
    for e, name in enumerate(data.eps["env_name"]):
        by_task[str(name)].append(e)
    cands = {}
    for t, es in by_task.items():
        if kind == "success":
            s, f = [e for e in es if succ[e]], [e for e in es if not succ[e]]
            cands[t] = [(a, b) for a in s for b in f]
        else:
            assert kind == "progress", kind
            f = [e for e in es if not succ[e] and np.isfinite(dist[e])] if not t.startswith("reach") else []
            cands[t] = [(a, b) if dist[a] < dist[b] else (b, a) for i, a in enumerate(f) for b in f[i + 1:]
                        if abs(dist[a] - dist[b]) >= min_gap]
    tasks = sorted(t for t, c in cands.items() if c)
    if not tasks:
        return []
    out = []
    for i in range(n_pairs):
        t = tasks[i % len(tasks)]
        a, b = cands[t][int(rng.integers(len(cands[t])))]
        out.append((int(a), int(b), t))
    return out


def real_episodes(data, eps) -> dict[int, dict]:
    """The recorded episodes: every frame, the final state (ground truth)."""
    ep = data.steps["episode"]
    out = {}
    for e in set(eps):
        rows = np.nonzero(ep == e)[0]
        out[e] = {"frames": [data.steps["image"][r] for r in rows], "object_offset": data.steps["object_offset"][rows[-1]],
                  "goal_offset": data.steps["goal_offset"][rows[-1]], "success": bool(data.steps["success"][rows].any()),
                  "success_prob": float(data.steps["success"][rows].any())}
    return out


def wam_episodes(data, eps, checkpoint: str, sample_steps: int) -> dict[int, dict]:
    """What a WAM imagines for each episode, from its first observation with its recorded moves: every frame, the
    predicted object / goal offsets, success (the head ever >= 0.5) and the highest success probability."""
    from vlmrl.wam.adapter import MetaWorldWAM
    wam = MetaWorldWAM(checkpoint, sample_steps=sample_steps)
    eps = sorted(set(eps))
    ep = data.steps["episode"]
    rows = [np.nonzero(ep == e)[0] for e in eps]
    starts = data.start_states([r[0] for r in rows])
    states = wam.init(starts)
    out = [{"frames": [s["image"]], "object_offset": s["object_offset"], "goal_offset": s["goal_offset"],
            "success": False, "success_prob": 0.0} for s in starts]
    for t in range(max(len(r) for r in rows) - 1):
        live = [i for i, r in enumerate(rows) if t < len(r) - 1]
        acts = np.stack([data.steps["action"][rows[i][t]] for i in live])
        nxt, fr, ex = wam.step([states[i] for i in live], acts)
        for j, i in enumerate(live):
            states[i] = nxt[j]
            p = float(ex["success_prob"][j])
            out[i]["frames"].append(fr[j])
            out[i].update(object_offset=ex["object_offset"][j], goal_offset=ex["goal_offset"][j],
                          success=out[i]["success"] or p >= 0.5, success_prob=max(out[i]["success_prob"], p))
    return dict(zip(eps, out))


def onestep_episodes(data, n_pairs: int, checkpoint: str, sample_steps: int, rng) -> tuple[list, dict]:
    """One-move pairs: from recorded states (any step but the last, expert-labelled), the scripted expert's move
    against a random move (uniform direction, 2-10 cm, random grip), each imagined one step by the WAM. The expert's
    move is taken as the better one. Returns (pairs, episodes) like ``episode_pairs`` / ``wam_episodes``."""
    from vlmrl.wam.adapter import MetaWorldWAM
    from vlmrl.wam.data import clip_move
    ep = data.steps["episode"]
    ok = np.r_[ep[1:] == ep[:-1], False] & np.isfinite(data.steps["expert_action"]).all(1)
    rows = rng.choice(np.nonzero(ok)[0], size=min(n_pairs, int(ok.sum())), replace=False)
    expert = clip_move(data.steps["expert_action"][rows])
    d = rng.normal(size=(len(rows), 3))
    rand = np.c_[d / np.linalg.norm(d, axis=1, keepdims=True) * rng.uniform(2, 10, (len(rows), 1)),
                 rng.choice([-1.0, 0.0, 1.0], len(rows))].astype(np.float32)
    wam = MetaWorldWAM(checkpoint, sample_steps=sample_steps)
    starts = data.start_states(rows)
    episodes, pairs = {}, []
    for tag, moves in (("expert", expert), ("random", rand)):
        states = wam.init(starts)
        _, fr, ex = wam.step(states, moves)
        for i, r in enumerate(rows):
            e = {"frames": [starts[i]["image"], fr[i]], "object_offset": ex["object_offset"][i],
                 "goal_offset": ex["goal_offset"][i], "success": bool(ex["success"][i]),
                 "success_prob": float(ex["success_prob"][i])}
            if "value" in ex:
                e["value"] = float(ex["value"][i])
            episodes[(tag, int(r))] = e
    for r in rows:
        pairs.append((("expert", int(r)), ("random", int(r)), str(data.eps["env_name"][ep[r]])))
    return pairs, episodes


def traj(e: dict, task: str):
    """The fields the preferences read: the task (``e["instruction"]`` if given, else the task name's), every frame
    (turn i: obs = frame i, result = frame i + 1), the final offsets, success and the success probability."""
    g = e.get("goal_offset")
    g = None if g is None or not np.isfinite(np.asarray(g, float)).all() else g
    fr = e["frames"]
    turns = []
    for i in range(max(1, len(fr) - 1)):
        last = i == len(fr) - 2 or len(fr) == 1
        extras = {"object_offset": e.get("object_offset"), "goal_offset": g} if last else {}
        info = {"success_prob": e.get("success_prob", float(e["success"])),
                **({"value": e["value"]} if "value" in e else {})} if last else {}
        res = NS(obs=NS(image=fr[min(i + 1, len(fr) - 1)], extras=extras), info=info)
        turns.append(NS(obs=NS(image=fr[i], extras={}), result=res))
    start = {"env_name": task, **({"instruction": e["instruction"]} if e.get("instruction") else {})}
    return NS(start_state=start, turns=turns, success=e["success"], end_reason="max_turns")


def rank(pref, pairs, episodes) -> dict:
    """How often ``pref`` (both orders averaged) prefers the better episode of each pair; a tie counts half."""
    ab = [(traj(episodes[s], t), traj(episodes[f], t)) for s, f, t in pairs]
    t0 = time.time()
    fwd = np.asarray(pref.compare(ab), float)                # P(A = the better episode wins)
    rev = np.asarray(pref.compare([(b, a) for a, b in ab]), float)
    p = (fwd + (1 - rev)) / 2
    per_task = defaultdict(list)
    for (_, _, t), x in zip(pairs, p):
        per_task[t].append(x)
    acc = lambda xs: float(np.mean([1.0 if x > 0.5 else 0.5 if x == 0.5 else 0.0 for x in xs]))
    return {"accuracy": acc(p), "tie_rate": float(np.mean(p == 0.5)), "says_A_rate": float(np.mean(np.r_[fwd, rev] == 1.0)),
            "seconds": round(time.time() - t0, 1), "per_task": {t: round(acc(v), 3) for t, v in sorted(per_task.items())}}


def state_rules() -> dict:
    """Preferences from (predicted) state instead of a VLM: ``pref_wam_obj``'s rule and its parts."""
    from vlmrl.rewards import LexPreference, _obj_to_goal, wam_object_first, wam_value_first
    obj = lambda t: float("nan") if _obj_to_goal(t) is None else -_obj_to_goal(t)
    return {"pref_wam_obj": wam_object_first(), "pref_wam_value": wam_value_first(),
            "value_margin_0": wam_value_first(0.0, False), "value_margin_0.02": wam_value_first(0.02, False),
            "success_head": LexPreference([(lambda t: float(t.success), 0.5)]),
            "object_to_goal": LexPreference([(obj, 1.0)])}


def vlm_judge(name: str, ab_tokens: int):
    from vlmrl import judges
    from vlmrl.rewards import VLMJudgePreference
    if name == "ab":
        return VLMJudgePreference(use="base", max_new_tokens=ab_tokens)
    if name in ("rlvlmf", "rlvlmf1"):
        return judges.RLVLMFPreference(stages=2 if name == "rlvlmf" else 1)
    return judges.DnAProgress(method=name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="episode shards (globs, comma-separated; s3:// globs are fetched)")
    ap.add_argument("--tasks", default="ML10", help="task classes (vlmrl.wam.data.resolve_tasks)")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--vllm_url", default="http://localhost:8000")
    ap.add_argument("--judges", default="ab", help="ab, rlvlmf, rlvlmf1, dna, decompose, naive ('' = state rules only)")
    ap.add_argument("--pair_kinds", default="success", help="success, progress")
    ap.add_argument("--pairs", type=int, default=200, help="pairs per kind")
    ap.add_argument("--min_gap", type=float, default=5.0, help="progress pairs: cm between the final distances")
    ap.add_argument("--thinking", action="store_true", help="let the judge think (enable_thinking; longer replies)")
    ap.add_argument("--max_new_tokens", type=int, default=16, help="the ab judge's reply length")
    ap.add_argument("--wam", default="", help="also judge what this WAM checkpoint imagines")
    ap.add_argument("--sample_steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--request_timeout", type=float, default=1800.0)
    ap.add_argument("--out", default="runs/probe_judge")
    a = ap.parse_args()
    import glob

    from vlmrl.remote import local_copy
    paths = [p for g in a.data.split(",") for p in sorted(glob.glob(local_copy(g.strip())))]
    data = load_episodes(paths).select(resolve_tasks(a.tasks))
    kinds = [k for k in a.pair_kinds.split(",") if k]
    pairs = {k: episode_pairs(data, a.pairs, k, np.random.default_rng(a.seed), a.min_gap) for k in kinds if k != "onestep"}
    pairs = {k: v for k, v in pairs.items() if v}
    onestep = None
    if "onestep" in kinds:
        assert a.wam, "pair_kinds=onestep needs --wam (both moves are imagined)"
        onestep = onestep_episodes(data, a.pairs, local_copy(a.wam), a.sample_steps, np.random.default_rng(a.seed))
    eps = [e for ps in pairs.values() for s, f, _ in ps for e in (s, f)]
    episodes = {"real": real_episodes(data, eps)}
    if a.wam and eps:
        episodes["wam"] = wam_episodes(data, eps, local_copy(a.wam), a.sample_steps)
    names = [j for j in a.judges.split(",") if j]
    res = {"model": a.model if names else None, "thinking": a.thinking, "pairs": {k: len(v) for k, v in pairs.items()},
           "tasks": a.tasks, "data": a.data, "wam_checkpoint": a.wam or None, "results": {}}
    os.makedirs(a.out, exist_ok=True)

    def record(key, r):
        res["results"][key] = r
        print(f"{key}: accuracy {r['accuracy']:.3f} ties {r['tie_rate']:.2f} ({r['seconds']}s)  {r['per_task']}",
              flush=True)
        with open(os.path.join(a.out, "metrics.json"), "w") as f:
            json.dump(res, f, indent=1)

    rules = state_rules()
    if onestep is not None:                                  # one imagined move: the expert's vs a random one
        for k, r in rules.items():
            record(f"onestep/wam/{k}", rank(r, onestep[0], onestep[1]))
    for kind, ps in pairs.items():
        record(f"{kind}/real/object_to_goal", rank(rules["object_to_goal"], ps, episodes["real"]))   # true state
        if "wam" in episodes:
            for k, r in rules.items():
                record(f"{kind}/wam/{k}", rank(r, ps, episodes["wam"]))
    if names:
        from vlmrl.vllm_client import VLLMServerGenerator
        gen = VLLMServerGenerator(a.vllm_url, a.model, os.path.join(a.out, "unused_adapters"),
                                  chat_template_kwargs={"enable_thinking": bool(a.thinking)},
                                  request_timeout=a.request_timeout)
        for name in names:
            judge = vlm_judge(name, a.max_new_tokens)
            judge.bind(generator=gen)
            for kind, ps in pairs.items():
                for cond, ep in episodes.items():
                    record(f"{kind}/{cond}/{name}", rank(judge, ps, ep))
            if getattr(judge, "last_replies", None):        # a few of D&A's stage replies, to inspect
                sample = list(judge.last_replies.values())[:6]
                with open(os.path.join(a.out, f"replies_{name}.json"), "w") as f:
                    json.dump(sample, f, indent=1)


if __name__ == "__main__":
    main()
