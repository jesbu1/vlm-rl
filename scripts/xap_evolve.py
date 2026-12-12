"""X-as-Policies' pre-test evolution on Metaworld, then the frozen programs on the held-out evaluation.

For every training task, ``x_harness.EvolutionLoop`` (the harness's own loop: first draft, then gated rounds on the
training seeds only, the four-part selection gate) evolves one program with a code writer served by vLLM, and freezes
it. Held-out tasks get one program each, written zero-shot from the same request (the harness's first draft, greedy;
optionally with the skill cards the frozen training programs export), and nothing is evolved or run on them before
their evaluation. Then every program runs on the eval sets' start states, the same episodes as the trainer's evals
(``TaskSampler`` eval samplers, ``rng(10_000 + seed)``), in worker subprocesses.

    ENABLE_LORA=0 scripts/launch_vllm.sh Qwen/Qwen3.5-9B 8011 0 &
    python scripts/xap_evolve.py --model Qwen/Qwen3.5-9B --vllm_url http://localhost:8011 --benchmark ML10 \\
        --rounds 8 --out runs/xap_evolve/q35-9b-ml10 --sets train_tasks=train:100,heldout_tasks=test:100

Writes ``<out>/programs/<task>/evolved.py`` (frozen, with its ``FROZEN.json`` and ``evolved.rounds.json``),
``<out>/drafts/<task>.py`` (each training task's first draft, round 0), ``<out>/evolution.json`` (per task: start,
verdicts, training-seed scores, model calls and tokens) and ``<out>/metrics.json`` (success per eval set and task for
the evolved programs and, for comparison, the first drafts). A re-run reuses frozen programs and cached replies.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def parse_sets(spec: str) -> list[tuple[str, str, int]]:
    out = []
    for part in spec.split(","):
        name, rest = part.split("=")
        split, n = rest.split(":")
        out.append((name.strip(), split.strip(), int(n)))
    return out


def make_vlm(a, greedy: bool = False, cache: str | None = None):
    import x_harness as xh
    from vlmrl.harness.xap_metaworld import local_vlm
    vlm = local_vlm(a.model, a.vllm_url.rstrip("/") + "/v1", chat_template_kwargs={"enable_thinking": bool(a.thinking)},
                    temperature=0.0 if greedy else a.temperature, top_p=None if greedy else a.top_p,
                    max_tokens=a.max_tokens, timeout=a.request_timeout)
    return xh.CachedVLM(vlm, xh.ReplyCache(cache)) if cache else vlm


def bench(a):
    from vlmrl.harness.xap_metaworld import MetaWorldBenchmark
    return MetaWorldBenchmark(a.benchmark, seed=a.seed, train_seeds=a.train_seeds, policy=base_policy(a))


def base_policy(a):
    return json.loads(a.base_policy) if a.base_policy else None


def evolve_task(args):
    """One training task's evolution (in its own process: x_harness's deadlines need the main thread)."""
    a, task = args
    import x_harness as xh
    from x_harness.harness.evolution import EvolutionLoop
    out = os.path.join(a.out, "programs", task, "evolved.py")     # one FROZEN.json per (benchmark, task) directory
    summary_path = os.path.join(a.out, "evolution", f"{task}.json")
    if os.path.exists(summary_path):
        return json.load(open(summary_path))
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    os.makedirs(os.path.join(a.out, "drafts"), exist_ok=True)
    log = open(os.path.join(a.out, "evolution", f"{task}.log"), "a")
    vlm = make_vlm(a, cache=os.path.join(a.out, "cache", f"{task}.jsonl"))
    b = bench(a)

    class Loop(EvolutionLoop):
        def first_draft(self, initial_source):
            src, how = super().first_draft(initial_source)
            self.draft_source = src
            return src, how

    cards = xh.SkillCardLibrary(None) if a.skill_cards else None
    loop = Loop(b, task, vlm, rounds=a.rounds, out=None if os.path.exists(out) else out, start="auto",
                skill_library=cards, log=lambda t: (log.write(t + "\n"), log.flush()))
    t0 = time.time()
    if os.path.exists(out):                       # frozen by an earlier, interrupted run
        src = open(out).read()
        res = {"source": src, "start": "frozen", "history": [], "evaluation": loop.score(src), "manifest": {}}
        loop.draft_source = None
    else:
        res = loop.run()
    draft = getattr(loop, "draft_source", None)
    if draft:
        with open(os.path.join(a.out, "drafts", f"{task}.py"), "w") as f:
            f.write(draft)
    rows = _cache_rows(os.path.join(a.out, "cache", f"{task}.jsonl"))
    tokens = {k: sum(int((r.get("reply") or {}).get(k) or 0) for r in rows) for k in ("input_tokens", "output_tokens")}
    s = {"task": task, "start": res["start"], "verdicts": [e["verdict"] for e in res["history"]],
         "train_scores": {"start": (res["history"][0]["scores"] if res["history"] else None),
                          "final": {"successes": res["evaluation"]["successes"], "n": res["evaluation"]["n"],
                                    "progress": round(res["evaluation"]["progress"], 4)}},
         "vlm_calls": loop.vlm_calls, **tokens, "seconds": round(time.time() - t0, 1),
         "sha256": res.get("sha256"), "has_draft": draft is not None}
    json.dump(s, open(summary_path, "w"), indent=2)
    b.close()
    return s


def _cache_rows(path):
    if not os.path.exists(path):
        return []
    rows = []
    for line in open(path):
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return rows


def heldout_program(a, task, cards):
    """A held-out task's program, zero-shot: the harness's first draft (greedy), nothing run on the task."""
    from x_harness.harness.evolution import EvolutionLoop
    path = os.path.join(a.out, "heldout", f"{task}{'_cards' if cards is not None else ''}.py")
    if os.path.exists(path):
        return open(path).read()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    vlm = make_vlm(a, greedy=True, cache=os.path.join(a.out, "cache", f"heldout_{task}.jsonl"))
    loop = EvolutionLoop(bench(a), task, vlm, rounds=0, start="draft", skill_cards=cards)
    src, how = loop.first_draft(None)
    src = src or ""                                   # no loadable program: it runs as an invalid one
    with open(path, "w") as f:
        f.write(src)
    return src


def card_library(a, sources: dict, scores: dict):
    """The skill cards the frozen training programs export (x_harness.SkillCardLibrary; training evidence only)."""
    import x_harness as xh
    lib = xh.SkillCardLibrary(os.path.join(a.out, "skill_cards.json"))
    for task, src in sources.items():
        sc = scores.get(task) or {}
        if sc.get("successes", 0) > 0:
            lib.add_from_program(src, task=task, evidence={"split": "train", "successes": sc["successes"],
                                                           "episodes": sc.get("n", 0)})
    return lib


def evaluate(a, programs: dict, sets) -> dict:
    """Success per eval set and task of {task: source} on the eval sets' start states (as the trainer's evals)."""
    from vlmrl.envs.xap import ProgramVecEnv, XAPConfig, make_xap_metaworld
    m, rows = {}, {}
    env = ProgramVecEnv(XAPConfig(benchmark=a.benchmark, seed=a.seed, train_seeds=a.train_seeds, workers=a.workers,
                                  base_policy=base_policy(a), mem_gb=0 if a.base_policy else 8.0))
    try:
        for name, split, n in sets:
            b = make_xap_metaworld(XAPConfig(benchmark=a.benchmark, seed=a.seed, eval_split=split))
            starts = b.eval_sampler.sample(n, np.random.default_rng(10_000 + a.seed))
            env.reset(starts)
            res = env.run([env._job(k, programs.get(s["env_name"]) or "") for k, s in enumerate(starts)])
            m[f"eval/{name}/success"] = float(np.mean([r["success"] for r in res]))
            m[f"eval/{name}/invalid_frac"] = float(np.mean([r["invalid"] for r in res]))
            by: dict[str, list[float]] = {}
            for s, r in zip(starts, res):
                by.setdefault(s["env_name"], []).append(float(r["success"]))
            m.update({f"eval/{name}/task/{k}/success": float(np.mean(v)) for k, v in sorted(by.items())})
            rows[name] = [{"env_name": s["env_name"], "task": s["task"], "status": r["status"], "success": r["success"],
                           "invalid": r["invalid"], "error": (r.get("program_error") or "")[:300]}
                          for s, r in zip(starts, res)]
        if len(sets) > 1:
            m["eval/success"] = float(np.mean([m[f"eval/{n}/success"] for n, _, _ in sets]))
    finally:
        env.close()
    return {"metrics": m, "episodes": rows}


def wait_ready(url: str, timeout: float = 3600.0) -> None:
    import urllib.request
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"{url}/v1/models", timeout=10) as r:
                if r.status == 200:
                    return
        except Exception:  # noqa: BLE001 - not up yet
            pass
        time.sleep(10)
    raise TimeoutError(f"vLLM server at {url} not ready after {timeout:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="")
    ap.add_argument("--vllm_url", default="http://localhost:8011")
    ap.add_argument("--benchmark", default="ML10")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_seeds", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=8, help="evolution rounds per training task (the paper: 4-8)")
    ap.add_argument("--tasks", default="", help="comma-separated training tasks (default: all)")
    ap.add_argument("--sets", default="train_tasks=train:100,heldout_tasks=test:100", help="name=eval_split:episodes,...")
    ap.add_argument("--thinking", action="store_true", help="chat_template_kwargs.enable_thinking=true")
    ap.add_argument("--temperature", type=float, default=0.7, help="sampling temperature of the evolution's model calls")
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_tokens", type=int, default=4096)
    ap.add_argument("--request_timeout", type=float, default=1800.0)
    ap.add_argument("--base_policy", default="", help='JSON base-policy spec, e.g. \'{"kind": "wam", "checkpoint": '
                    '"<wam.pt or s3 uri>"}\': adds the policy control; evolution then also scores the policy-alone wrapper')
    ap.add_argument("--skill_cards", action="store_true",
                    help="programs may export skill cards; held-out programs are also written with the cards shown")
    ap.add_argument("--procs", type=int, default=10, help="training tasks evolved in parallel")
    ap.add_argument("--workers", type=int, default=0, help="episode workers for the final evaluation")
    ap.add_argument("--eval_program", default="", help="only evaluate this program file on every task (no model)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.eval_program:                            # no model: one given program for every task (a reference)
        src = open(a.eval_program).read()
        b = bench(a)
        r = evaluate(a, {t: src for t in b.tasks()}, parse_sets(a.sets))
        json.dump({"program": os.path.basename(a.eval_program), **r["metrics"]},
                  open(os.path.join(a.out, "metrics.json"), "w"), indent=2)
        json.dump(r["episodes"], open(os.path.join(a.out, "episodes.json"), "w"), indent=1)
        print(json.dumps(r["metrics"], indent=2))
        return
    wait_ready(a.vllm_url)
    b = bench(a)
    train = [t for t in b.train_tasks() if not a.tasks or t in a.tasks.split(",") or t.removesuffix("-v3") in a.tasks.split(",")]
    heldout = b.test_tasks()
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(a.procs, len(train))) as pool:
        summaries = pool.map(evolve_task, [(a, t) for t in train], chunksize=1)
    t_evolve = time.time() - t0
    json.dump(summaries, open(os.path.join(a.out, "evolution.json"), "w"), indent=2)
    evolved = {t: open(os.path.join(a.out, "programs", t, "evolved.py")).read() for t in train}
    drafts = {t: open(os.path.join(a.out, "drafts", f"{t}.py")).read() for t in train
              if os.path.exists(os.path.join(a.out, "drafts", f"{t}.py"))}
    variants = {"plain": None}
    if a.skill_cards:
        variants["cards"] = card_library(a, evolved, {s["task"]: s["train_scores"]["final"] for s in summaries})
    held = {v: {t: heldout_program(a, t, cards) for t in heldout} for v, cards in variants.items()}
    sets = parse_sets(a.sets)
    out = {"model": a.model, "benchmark": a.benchmark, "rounds": a.rounds, "thinking": a.thinking,
           "temperature": a.temperature, "skill_cards": a.skill_cards, "evolve_seconds": round(t_evolve, 1),
           "vlm_calls": sum(s["vlm_calls"] for s in summaries),
           "input_tokens": sum(s.get("input_tokens", 0) for s in summaries),
           "output_tokens": sum(s.get("output_tokens", 0) for s in summaries)}
    for v, progs in held.items():
        r = evaluate(a, {**evolved, **progs}, sets)
        out[f"evolved_{v}"] = r["metrics"]
        json.dump(r["episodes"], open(os.path.join(a.out, f"episodes_evolved_{v}.json"), "w"), indent=1)
    if drafts:
        r = evaluate(a, {**drafts, **held["plain"]}, sets)
        out["drafts"] = r["metrics"]
        json.dump(r["episodes"], open(os.path.join(a.out, "episodes_drafts.json"), "w"), indent=1)
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(os.path.join(a.out, "metrics.json"), "w"), indent=2)
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if "/task/" not in kk})
                      for k, v in out.items()}, indent=2))


if __name__ == "__main__":
    main()
