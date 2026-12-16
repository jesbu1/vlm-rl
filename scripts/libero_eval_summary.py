"""Per-category success of a LIBERO run's evaluations (configs/experiment/libero_flexpi.yaml: one eval set over every
category) from its metrics.jsonl, and the plateau rule (training-task and held-out 3-eval means no higher than 60
steps earlier + 0.02, after step 120).

    python scripts/libero_eval_summary.py runs/libero_flexpi/metrics.jsonl [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np

TRAIN = {"libero_spatial": range(0, 7), "libero_object": range(0, 7)}


def category(task: str) -> str:
    suite, tid = task.rsplit(":", 1)
    if suite.endswith("_swap"):
        return "pro_positions"
    if suite.endswith("_object") and suite != "libero_object":
        return "pro_objects"
    if suite.endswith("_lan"):
        return "pro_language"
    return "train_tasks" if int(tid) in TRAIN.get(suite, ()) else "heldout_tasks"


def summarize(rows: list[dict], prefix: str = "eval", categories: dict | None = None, metric: str = "success") -> list[dict]:
    """Per eval row, the mean success (``metric``: or another per-task metric, e.g. ``reason_frac``) per category
    (``categories``: task -> category, e.g. LIBERO-PLUS's from ``scripts/libero_plus_tasks.py``; otherwise
    ``category``)."""
    out = []
    pat = re.compile(rf"^{prefix}/task/(.+)/{metric}$")
    for r in rows:
        tasks = {m.group(1): v for k, v in r.items() if (m := pat.match(k))}
        if not tasks:
            continue
        cats: dict[str, list[float]] = {}
        for t, v in tasks.items():
            cats.setdefault((categories or {}).get(t) or category(t), []).append(v)
        out.append({"step": r["step"], **{c: float(np.mean(v)) for c, v in sorted(cats.items())}})
    return out


def plateau(evals: list[dict], keys=("train_tasks", "heldout_tasks"), window: int = 3, back: int = 60,
            min_step: int = 120, eps: float = 0.02) -> bool:
    """True once every key's mean over the last ``window`` evals is no higher than its mean ``back`` steps earlier
    + ``eps`` (and the run is past ``min_step``)."""
    if not evals or evals[-1]["step"] < min_step:
        return False
    now = evals[-window:]
    old = [e for e in evals if e["step"] <= evals[-1]["step"] - back][-window:]
    if len(old) < window:
        return False
    return all(np.mean([e[k] for e in now]) <= np.mean([e[k] for e in old]) + eps for k in keys)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("metrics")
    p.add_argument("--json", default=None)
    p.add_argument("--prefix", default="eval", help="the eval set's log prefix (named sets: eval/<name>)")
    p.add_argument("--categories", default=None, help="scripts/libero_plus_tasks.py's output (its task categories)")
    p.add_argument("--metric", default="success", help="a per-task metric: success | reason_frac")
    a = p.parse_args()
    rows = [json.loads(l) for l in open(a.metrics) if l.strip()]
    cats = json.load(open(a.categories))["categories"] if a.categories else None
    evals = summarize(rows, a.prefix, cats, a.metric)
    keys = sorted({k for e in evals for k in e if k != "step"})
    print("step " + " ".join(f"{k:>14s}" for k in keys))
    for e in evals:
        print(f"{e['step']:4d} " + " ".join(f"{e.get(k, float('nan')):14.2f}" for k in keys))
    print("plateau:", plateau(evals))
    if a.json:
        json.dump(evals, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
