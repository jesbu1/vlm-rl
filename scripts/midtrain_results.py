"""Tables of the mid-training evaluations (docs/training/midtraining.md): per policy, success by category on the main
set, LIBERO-PLUS (its two halves merged) and the main set in domain R, with episode counts; and the forgetting
benchmarks. Reads ``scripts/libero_job.sh``'s output dirs (``<tag>_<set>/metrics.jsonl``) and
``scripts/midtrain_forgetting.py``'s JSON.

    python scripts/midtrain_results.py --evals runs/mid_evals_motion runs/mid_evals_answer --forgetting f.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from libero_eval_summary import category  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN = ["train_tasks", "heldout_tasks", "pro_positions", "pro_objects", "pro_language"]
PLUS = ["plus_background", "plus_camera", "plus_language", "plus_layout", "plus_light", "plus_robot_init"]
_TASK = re.compile(r"^eval/task/(.+)/success$")


def per_task(path: str) -> tuple[dict, dict]:
    """(task -> success, the step-0 row) of an eval-only run."""
    rows = [json.loads(line) for line in open(path) if line.strip()]
    row = next(r for r in rows if r.get("step") == 0 and "eval/success" in r)
    return {m.group(1): v for k, v in row.items() if (m := _TASK.match(k))}, row


def table(tasks: dict, cats: dict | None, keys: list, per_episode: int) -> dict:
    by: dict = {}
    for t, v in tasks.items():
        by.setdefault((cats or {}).get(t) or category(t), []).append(v)
    out = {k: (float(np.mean(by[k])), len(by[k]) * per_episode) for k in keys if k in by}
    allv = [v for vs in by.values() for v in vs]
    out["all"] = (float(np.mean(allv)), len(allv) * per_episode)
    return out


def collect(dirs) -> dict:
    """{tag: {set: {category: (success, episodes)}, ...}} from libero_job.sh output dirs."""
    plus_cats = json.load(open(os.path.join(ROOT, "configs/libero/plus_tasks.json")))["categories"]
    res: dict = {}
    for d in dirs:
        for m in sorted(glob.glob(os.path.join(d, "*", "metrics.jsonl"))):
            run = os.path.basename(os.path.dirname(m))
            tag, _, s = run.rpartition("_")
            if len(dirs) > 1:                     # the same tag in several eval dirs (arms): keep them apart
                tag = f"{os.path.basename(os.path.normpath(d))}/{tag}"
            if s in ("plus0", "plus1"):
                tasks, row = per_task(m)
                r = res.setdefault(tag, {}).setdefault("_plus", {"tasks": {}, "rows": []})
                r["tasks"].update(tasks)
                r["rows"].append(row)
                continue
            if s == "R" and tag.endswith("_main"):
                tag, s = tag[:-len("_main")], "main_R"
            if s not in ("main", "main_R"):
                continue
            tasks, row = per_task(m)
            res.setdefault(tag, {})[s] = {**table(tasks, None, MAIN, 4), **extras([row])}
    for tag, r in res.items():
        if "_plus" in r:
            p = r.pop("_plus")
            r["plus"] = {**table(p["tasks"], plus_cats, PLUS, 1), **extras(p["rows"])}
    return res


EXTRA = {"turn limit": "eval/end_max_turns", "invalid": "eval/end_invalid", "reason frac": "eval/reason_frac",
         "point err": "eval/point_err", "point in box": "eval/point_in_box",
         "claims hold when empty": "eval/claims_hold_when_empty"}


def extras(rows: list[dict]) -> dict:
    """The per-set diagnostics (turn-limit and invalid endings, reasoning rate, locate's point metrics), averaged over
    the rows (LIBERO-PLUS's two halves weigh the same: 48 episodes each)."""
    out = {}
    for name, key in EXTRA.items():
        v = [r[key] for r in rows if r.get(key) is not None]
        out[name] = float(np.mean(v)) if v else None
    return out


def fmt(cell) -> str:
    return f"{cell[0]:.2f} ({cell[1]})" if isinstance(cell, tuple) else ("" if cell is None else f"{cell:.2f}")


def markdown(res: dict, forgetting: dict | None = None) -> str:
    out = []
    for s, keys in (("main", MAIN), ("main_R", MAIN), ("plus", PLUS)):
        tags = [t for t in res if s in res[t]]
        if not tags:
            continue
        out.append(f"\n**{s}** (success, episodes in brackets)\n")
        cols = [c for c in EXTRA if any(res[t][s].get(c) is not None for t in tags)]
        out.append("| policy | " + " | ".join(keys + ["all"] + cols) + " |")
        out.append("|---|" + "---|" * (len(keys) + 1 + len(cols)))
        for t in tags:
            r = res[t][s]
            out.append(f"| {t} | " + " | ".join(fmt(r.get(k)) for k in keys + ["all"] + cols) + " |")
    if forgetting:
        keys = ["cvbench/score", "cvbench/Count", "cvbench/Relation", "cvbench/Depth", "cvbench/Distance",
                "robospatial/configuration", "robospatial/compatibility", "robospatial/context", "robospatial/mean"]
        out.append("\n**forgetting** (accuracy)\n")
        out.append("| policy | " + " | ".join(k.split("/", 1)[1] if k != "cvbench/score" else "CV-Bench"
                                            for k in keys) + " |")
        out.append("|---|" + "---|" * len(keys))
        for t, r in forgetting.items():
            out.append(f"| {t} | " + " | ".join(fmt(r.get(k)) for k in keys) + " |")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--evals", nargs="*", default=[])
    p.add_argument("--forgetting", nargs="*", default=[])
    p.add_argument("--json", default=None)
    a = p.parse_args()
    res = collect(a.evals)
    fg = {}
    for f in a.forgetting:
        fg.update(json.load(open(f)))
    print(markdown(res, fg))
    if a.json:
        json.dump({"evals": res, "forgetting": {k: {x: y for x, y in v.items() if x != "replies"}
                                                for k, v in fg.items()}}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
