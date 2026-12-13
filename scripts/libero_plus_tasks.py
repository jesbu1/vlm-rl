"""An evaluation set of LIBERO-PLUS perturbations of given LIBERO tasks: ``--per`` tasks per (suite, perturbation
category), drawn evenly over the base tasks and difficulty levels, from LIBERO-PLUS's
``benchmark/task_classification.json``. Writes ``{"tasks": ["suite:id", ...], "categories": {"suite:id": category}}``
for ``env_kwargs.eval_tasks`` (served by ``vlmrl.flexpi.server --libero-root <LIBERO-PLUS>``) and
``scripts/libero_eval_summary.py --categories``.

    python scripts/libero_plus_tasks.py --plus <LIBERO-plus> --libero <LIBERO> --tasks libero_spatial:0-6 \\
        libero_object:0-6 --out plus_tasks.json
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np

CATEGORIES = {"Camera Viewpoints": "plus_camera", "Light Conditions": "plus_light", "Background Textures":
              "plus_background", "Objects Layout": "plus_layout", "Language Instructions": "plus_language",
              "Robot Initial States": "plus_robot_init", "Sensor Noise": "plus_noise"}


def base_names(libero_root: str) -> dict[str, list[str]]:
    """The original suites' task names in benchmark order (LIBERO's ``libero_suite_task_map``)."""
    ns: dict = {}
    exec(open(os.path.join(libero_root, "libero", "libero", "benchmark", "libero_suite_task_map.py")).read(), ns)
    return ns["libero_task_map"]


def select(classification: dict, bases: dict[str, list[str]], tasks, per: int, skip=("Sensor Noise",),
           seed: int = 0) -> dict:
    """``per`` perturbed tasks per (suite, category) whose base task is one of ``tasks`` [(suite, id)], the base tasks
    and difficulty levels in turn."""
    rng = np.random.default_rng(seed)
    want = defaultdict(dict)
    for suite, tid in tasks:
        want[suite][bases[suite][tid]] = tid
    out, cats = [], {}
    for suite, names in want.items():
        pool = defaultdict(lambda: defaultdict(list))         # category -> (base, level) -> [id]
        for x in classification[suite]:
            if x["category"] in skip:
                continue
            base = max((b for b in names if x["name"].startswith(b + "_")), key=len, default=None)
            if base is not None:
                pool[x["category"]][(base, x["difficulty_level"])].append(x["id"] - 1)
        for cat in sorted(pool):
            cells = sorted(pool[cat])
            for c in cells:
                rng.shuffle(pool[cat][c])
            order = [cells[i] for i in rng.permutation(len(cells))]
            picked, i = [], 0
            while len(picked) < per and any(pool[cat][c] for c in order):
                c = order[i % len(order)]
                if pool[cat][c]:
                    picked.append(pool[cat][c].pop())
                i += 1
            for tid in sorted(picked):
                out.append(f"{suite}:{tid}")
                cats[f"{suite}:{tid}"] = CATEGORIES.get(cat, cat)
    return {"tasks": out, "categories": cats}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plus", required=True, help="the LIBERO-PLUS checkout")
    p.add_argument("--libero", required=True, help="a LIBERO checkout with the original suites (e.g. LIBERO-PRO's)")
    p.add_argument("--tasks", nargs="+", required=True, help="base tasks, suite:a-b")
    p.add_argument("--per", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from vlmrl.envs.libero import parse_tasks
    cls = json.load(open(os.path.join(a.plus, "libero", "libero", "benchmark", "task_classification.json")))
    r = select(cls, base_names(a.libero), parse_tasks(a.tasks), a.per, seed=a.seed)
    json.dump(r, open(a.out, "w"), indent=1)
    n = defaultdict(int)
    for c in r["categories"].values():
        n[c] += 1
    print(len(r["tasks"]), "tasks", dict(n))


if __name__ == "__main__":
    main()
