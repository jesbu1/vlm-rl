# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8", "numpy"]
# ///
"""Build reports/plan_report.pdf: progress against docs/research_plan.md (claims, stages, exit tests).

    uv run scripts/make_plan_report.py                          # figures + tables from the cache, then pdflatex
    uv run scripts/make_plan_report.py --fetch --runs_uri <uri> # first refresh the cache from the RL job's outputs

The text lives in reports/plan_report.tex. Everything drawn from run outputs (the round-2 RL curves, the checkpoint
evaluations and the numbers the text quotes from them) is generated here into reports/figures/plan_*.pdf and
reports/tables/plan_*.tex from the cache in reports/data/plan/*.json, so the PDF rebuilds anywhere offline.

--fetch reads the round-2 RL job's output prefix (an s3:// URI, given with --runs_uri or $PLAN_RUNS_URI; never
committed) with the aws CLI: each run's metrics.jsonl (rl_<run>/) and the checkpoint evaluations (ev_<run>_s<k>/,
fin_<run>_s<k>/), and keeps only the numeric metrics this report uses. It also reads the clean re-evaluation job
(--clean_uri or $PLAN_CLEAN_URI; by default the RL job's sibling mid-r2-clean/): the clones and the RL finals on the
fixed simulator server, without env rebuilds. Evaluations that have not landed yet stay "pending" in the tables and
fill in on the next fetch.

Two caches are transcribed by hand, not fetched: reports/data/plan/stage1.json (Stage 1's RL runs from the clone with
the WAM executor, from docs/environments/libero.md on libero-wam2: imagination v2, the simulator control, and v3a /
v3b with empty "evals" until they report) and reports/data/plan/round3.json (mid-training round 3: the clean
re-measurement of round 2's M1a-when-needed checkpoints and the round-3 runs, "pending" until their evaluations are
added). Edit them there; the Stage-1 figure and table and the round-3 table follow.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports")
DATA = os.path.join(OUT, "data", "plan")
FIG = os.path.join(OUT, "figures")
TAB = os.path.join(OUT, "tables")
TEX = "plan_report.tex"

# the round-2 RL runs (docs/training/midtraining.md, "Round 2"): key -> label
RUNS = {"m1a": "M1a", "m0a": "M0-answer", "m1a_wn": "M1a-when-needed"}
# their starting clones on the pinned, batch-invariant stack (node P of round 2; docs/training/midtraining.md, round-2
# table), all measured with env rebuilds: main set and domain R 192 episodes, LIBERO-PLUS 96; hold claims on the main
# set and on LIBERO-PLUS
CLONES = {
    "m1a": {"main": 0.61, "R": 0.58, "plus": 0.73},
    "m0a": {"main": 0.55, "R": 0.58, "plus": 0.57},
    "m1a_wn": {"main": 0.67, "R": 0.71, "plus": 0.77, "claims": 0.14, "plus_claims": 0.13},
    "recipe": {"main": 0.53, "R": 0.52, "plus": 0.66},
}
# the clean re-evaluation's policy names -> (run key, "clone" | "final"); the recipe clone is the reference
CLEAN = {"clone": ("recipe", "clone"), "m0a": ("m0a", "clone"), "m1a": ("m1a", "clone"), "m1a_wn": ("m1a_wn", "clone"),
         "m0a_s90": ("m0a", "final"), "m1a_s100": ("m1a", "final"), "m1a_wn_s80": ("m1a_wn", "final")}
EVAL_KEYS = ["success", "end_max_turns", "grip_change_frac", "reason_frac", "reason_chars", "claims_hold_when_empty",
             "denies_hold_when_held", "empty_turns", "turns"]
ROLLOUT_KEYS = ["success", "score", "reason_frac", "reason_chars", "claims_hold_when_empty", "empty_turns",
                "grip_change_frac", "reply_tokens"]
# the main set's subsets, by per-task key (eval/task/<suite>:<id>/success)
SUBSETS = {
    "training": lambda s, i: s in ("libero_spatial", "libero_object") and i <= 6,
    "held_out": lambda s, i: s in ("libero_spatial", "libero_object") and i >= 7,
    "pro_positions": lambda s, i: s.endswith("_swap"),
    "pro_objects": lambda s, i: s == "libero_spatial_object",
    "pro_language": lambda s, i: s == "libero_spatial_lan",
}

# palette (same validated categorical slots and text tokens as scripts/make_results_pdf.py); Stage 1's figure is its
# own chart, so its two runs take slots 1 and 2 again
C = {"m1a": "#2a78d6", "m0a": "#eb6834", "m1a_wn": "#1baf7a"}
C_S1 = {"sim": "#2a78d6", "v2": "#eb6834"}
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8985", "#e6e5e1"


# ----------------------------------------------------------------------------- fetch

def _aws(*args) -> str | None:
    r = subprocess.run(["aws", "s3", *args], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def _jsonl(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def _num(v):
    return round(float(v), 5) if isinstance(v, (int, float)) else None


def _subsets(row: dict) -> dict:
    """Success per main-set subset from the per-task keys (equal episodes per task, so the task mean)."""
    per = {}
    for k, v in row.items():
        m = re.fullmatch(r"eval/task/([a-z_]+):(\d+)/success", k)
        if m:
            per[(m.group(1), int(m.group(2)))] = v
    out = {}
    for name, pick in SUBSETS.items():
        vals = [v for (s, i), v in per.items() if pick(s, i)]
        if vals:
            out[name] = {"success": round(sum(vals) / len(vals), 5), "tasks": len(vals)}
    return out


def fetch(uri: str):
    uri = uri.rstrip("/")
    os.makedirs(DATA, exist_ok=True)
    runs = {}
    for key, label in RUNS.items():
        text = _aws("cp", f"{uri}/rl_{key}/metrics.jsonl", "-")
        if text is None:
            print(f"  {key}: no metrics.jsonl")
            continue
        by_step = {}
        for r in _jsonl(text):            # a resumed run may repeat steps: the last write wins
            by_step[int(r["step"])] = r
        ev, ro = [], []
        for s in sorted(by_step):
            r = by_step[s]
            if "eval/success" in r:
                ev.append({"step": s, **{k: _num(r.get(f"eval/{k}")) for k in EVAL_KEYS if f"eval/{k}" in r},
                           "subsets": _subsets(r)})
            if "rollout/success" in r:
                ro.append({"step": s, **{k: _num(r.get(f"rollout/{k}")) for k in ROLLOUT_KEYS if f"rollout/{k}" in r}})
        runs[key] = {"label": label, "eval_episodes": 96, "eval": ev, "rollout": ro,
                     "last_step": max(by_step) if by_step else None}
        print(f"  {key}: {len(ev)} in-loop evals, {len(ro)} steps (last {runs[key]['last_step']})")

    listing = _aws("ls", f"{uri}/") or ""
    ckpt = {k: {} for k in RUNS}
    for line in listing.splitlines():
        m = re.fullmatch(r"\s*PRE (ev|fin)_(.+)_s(\d+)/", line)
        if not m or m.group(2) not in RUNS:
            continue
        kind, key, step = m.group(1), m.group(2), int(m.group(3))
        d = f"{m.group(1)}_{key}_s{step}"
        sub = _aws("ls", f"{uri}/{d}/") or ""
        entry = {"final": kind == "fin"}
        plus_halves = []
        for sl in sub.splitlines():
            sm = re.fullmatch(r"\s*PRE (.+)/", sl)
            if not sm:
                continue
            name = sm.group(1)
            text = _aws("cp", f"{uri}/{d}/{name}/metrics.jsonl", "-")
            rows = _jsonl(text) if text else []
            if not rows:
                continue                   # not landed yet
            r = rows[-1]
            res = {k: _num(r.get(f"eval/{k}")) for k in EVAL_KEYS if f"eval/{k}" in r}
            if name.endswith("_main_R"):
                entry["R"] = {**res, "episodes": 192, "subsets": _subsets(r)}
            elif name.endswith("_main"):
                entry["main"] = {**res, "episodes": 192, "subsets": _subsets(r)}
            elif re.search(r"_plus\d$", name):
                plus_halves.append(res)
        if plus_halves:
            n = len(plus_halves)
            entry["plus"] = {"success": round(sum(h["success"] for h in plus_halves) / n, 5), "episodes": 48 * n,
                             "halves": plus_halves}
            cl = [h.get("claims_hold_when_empty") for h in plus_halves]
            if all(c is not None for c in cl):
                entry["plus"]["claims_hold_when_empty"] = round(sum(cl) / n, 5)
        ckpt[key][str(step)] = entry
        print(f"  {d}: {', '.join(k for k in ('main', 'R', 'plus') if k in entry) or 'nothing landed yet'}")

    stamp = dt.datetime.now().astimezone().isoformat(timespec="minutes")
    with open(os.path.join(DATA, "rl_inloop.json"), "w") as f:
        json.dump({"fetched": stamp, "job": "mid-r2-rl", "runs": runs}, f, indent=1)
    with open(os.path.join(DATA, "rl_ckpt_evals.json"), "w") as f:
        json.dump({"fetched": stamp, "job": "mid-r2-rl", "clones_pinned": CLONES, "ckpt": ckpt}, f, indent=1)


def fetch_clean(uri: str):
    """The clean re-evaluation: <lane>/<policy>_main/ and <policy>_plus<k>/ (two halves of 48) under the job's prefix."""
    uri = uri.rstrip("/")
    pol = {}
    for line in (_aws("ls", f"{uri}/") or "").splitlines():
        m = re.fullmatch(r"\s*PRE (.+)/", line)
        if not m:
            continue
        lane = m.group(1)
        for sl in (_aws("ls", f"{uri}/{lane}/") or "").splitlines():
            sm = re.fullmatch(r"\s*PRE (.+)_(main|plus\d)/", sl)
            if not sm or sm.group(1) not in CLEAN:
                continue
            name, kind = sm.group(1), sm.group(2)
            text = _aws("cp", f"{uri}/{lane}/{name}_{kind}/metrics.jsonl", "-")
            rows = _jsonl(text) if text else []
            if not rows:
                continue
            r = rows[-1]
            res = {k: _num(r.get(f"eval/{k}")) for k in EVAL_KEYS if f"eval/{k}" in r}
            e = pol.setdefault(name, {})
            if kind == "main":
                e["main"] = {**res, "episodes": 192, "subsets": _subsets(r)}
            else:
                e.setdefault("plus_halves", []).append(res)
    for name, e in pol.items():
        h = e.pop("plus_halves", [])
        if h:
            n = len(h)
            e["plus"] = {"success": round(sum(x["success"] for x in h) / n, 5), "episodes": 48 * n, "halves": h}
            for k in ("claims_hold_when_empty", "reason_frac"):
                if all(x.get(k) is not None for x in h):
                    e["plus"][k] = round(sum(x[k] for x in h) / n, 5)
        print(f"  clean {name}: {', '.join(k for k in ('main', 'plus') if k in e)}")
    stamp = dt.datetime.now().astimezone().isoformat(timespec="minutes")
    with open(os.path.join(DATA, "clean_evals.json"), "w") as f:
        json.dump({"fetched": stamp, "job": "mid-r2-clean", "policies": pol}, f, indent=1)


def load():
    with open(os.path.join(DATA, "rl_inloop.json")) as f:
        inloop = json.load(f)
    with open(os.path.join(DATA, "rl_ckpt_evals.json")) as f:
        ck = json.load(f)
    p = os.path.join(DATA, "clean_evals.json")
    clean = json.load(open(p)) if os.path.exists(p) else {"policies": {}}
    ck["clean"] = clean
    for name, empty in (("stage1", {"runs": {}}), ("round3", {"clean_history": {}, "runs": []})):
        p = os.path.join(DATA, f"{name}.json")
        ck[name] = json.load(open(p)) if os.path.exists(p) else empty
    return inloop, ck


def _clean(ck, key, kind, what="main", field="success"):
    """A clean value: key = run key or "recipe", kind = "clone" | "final"."""
    for name, (k, kd) in CLEAN.items():
        if k == key and kd == kind:
            return ((ck.get("clean", {}).get("policies", {}).get(name) or {}).get(what) or {}).get(field)
    return None


def _clean_sub(ck, key, kind, sub):
    for name, (k, kd) in CLEAN.items():
        if k == key and kd == kind:
            e = (ck.get("clean", {}).get("policies", {}).get(name) or {}).get("main") or {}
            return (e.get("subsets", {}).get(sub) or {}).get("success")
    return None


# ----------------------------------------------------------------------------- figures

def style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelsize": 8.5, "axes.labelcolor": INK2, "axes.edgecolor": GRID,
        "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-", "xtick.color": INK2, "ytick.color": INK2,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.fontsize": 7.5, "legend.frameon": False, "lines.linewidth": 1.8, "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round", "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
        "text.color": INK,
    })


def end_labels(ax, items, x_text, min_gap=0.07):
    """Direct labels right of the plot at x_text, spread vertically so they don't collide; text in ink, a dot at each
    line's end carries identity, and a faint leader joins a line that ends early to its label."""
    lo, hi = ax.get_ylim()
    span = hi - lo
    order = sorted(range(len(items)), key=lambda i: items[i][1])
    placed, last = {}, -1e9
    for i in order:
        f = max((items[i][1] - lo) / span, last + min_gap)
        placed[i], last = f, f
    if last > 1.0:
        placed = {i: f - (last - 1.0) for i, f in placed.items()}
    for i, (x, y, text, color) in enumerate(items):
        yy = lo + placed[i] * span
        ax.annotate(text, xy=(x, y), xytext=(x_text, yy), fontsize=7.5, color=INK2, va="center",
                    annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=GRID, lw=0.8, shrinkA=0, shrinkB=3))
        ax.plot([x], [y], "o", ms=5, color=color, mec="white", mew=1.2, zorder=5, clip_on=False)


def save(fig, name):
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name))
    if os.environ.get("PREVIEW_DIR"):
        fig.savefig(os.path.join(os.environ["PREVIEW_DIR"], name.replace(".pdf", ".png")), dpi=200)
    plt.close(fig)


def fig_rl_main(inloop, ck):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    items = []
    for key, run in inloop["runs"].items():
        ev = [e for e in run["eval"] if e.get("success") is not None]
        if not ev:
            continue
        xs, ys = [e["step"] for e in ev], [e["success"] for e in ev]
        ax.plot(xs, ys, color=C[key], lw=1.6, alpha=0.75, marker="o", ms=3.2, mec="white", mew=0.6,
                label=run["label"])
        c0, c1, fs = _clean(ck, key, "clone"), _clean(ck, key, "final"), _final(ck, key)
        if c0 is not None:
            ax.plot([0], [c0], ls="none", marker="D", ms=5.5, mfc="white", mec=C[key], mew=1.6, zorder=6)
        if c1 is not None and fs is not None:
            ax.plot([fs], [c1], ls="none", marker="D", ms=5.5, mfc="white", mec=C[key], mew=1.6, zorder=6)
            text = f"{run['label']}  clean {c0:.2f} → {c1:.2f}" if c0 is not None else f"{run['label']}  clean {c1:.2f}"
            items.append((fs, c1, text, C[key]))
        else:
            items.append((xs[-1], ys[-1], f"{run['label']}  {ys[-1]:.2f} (step {xs[-1]})", C[key]))
    ax.set_ylim(0.5, 0.95)
    ax.set_xlim(-3, 103)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("GRPO step (step 0 = the clone)")
    ax.set_ylabel("success, main set")
    ax.set_title("Main-set success during RL in the simulator")
    # the noise scale of one 96-episode evaluation, drawn once
    ax.errorbar([4], [0.89], yerr=[[0.1], [0.0]], color=MUTED, lw=1.0, capsize=2.5)
    ax.text(6, 0.855, "±0.10: noise of one\n96-episode evaluation", fontsize=6.8, color=MUTED, va="center")
    h, l = ax.get_legend_handles_labels()
    h += [Line2D([], [], ls="-", marker="o", ms=3.2, color=MUTED, mec="white"),
          Line2D([], [], ls="none", marker="D", ms=5.5, mfc="white", mec=INK2, mew=1.4)]
    l += ["in-loop (96, env rebuilds)", "clean (192)"]
    ax.legend(h, l, loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=5, fontsize=6.8)
    end_labels(ax, items, x_text=106)
    save(fig, "plan_rl_main.pdf")


def _rolling(xs, ys, w=10):
    out_x, out_y = [], []
    for i in range(len(xs)):
        lo = max(0, i - w + 1)
        seg = [y for y in ys[lo:i + 1] if y is not None]
        if i >= w - 1 and seg:
            out_x.append(xs[i])
            out_y.append(sum(seg) / len(seg))
    return out_x, out_y


def fig_wn_faith(inloop, ck):
    import matplotlib.pyplot as plt
    run = inloop["runs"].get("m1a_wn")
    if not run:
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), sharex=True, gridspec_kw={"wspace": 0.3})
    for ax, key, title, ylim in (
            (axes[0], "claims_hold_when_empty", "(a) False hold claims (share of empty turns)", (0, 0.4)),
            (axes[1], "reason_frac", "(b) Turns with a rationale (reason_frac)", (0, 0.6))):
        ev = [e for e in run["eval"] if e.get(key) is not None]
        ro = [r for r in run["rollout"] if r.get(key) is not None]
        rx, ry = [r["step"] for r in ro], [r[key] for r in ro]
        ax.plot(rx, ry, color=MUTED, lw=0.7, alpha=0.45)
        mx, my = _rolling(rx, ry)
        ax.plot(mx, my, color=INK2, lw=1.6, label="training rollouts (48 per step; 10-step mean)")
        ex, ey = [e["step"] for e in ev], [e[key] for e in ev]
        ax.plot(ex, ey, color=C["m1a_wn"], lw=1.8, marker="o", ms=3.8, mec="white", mew=0.7,
                label="greedy main set, in-loop (96, env rebuilds)")
        cl = [(0, _clean(ck, "m1a_wn", "clone", "main", key)),
              (_final(ck, "m1a_wn"), _clean(ck, "m1a_wn", "final", "main", key))]
        cl = [(x, y) for x, y in cl if x is not None and y is not None]
        if cl:
            ax.plot([c[0] for c in cl], [c[1] for c in cl], ls="none", marker="s", ms=5.2, mfc="white",
                    mec=INK, mew=1.4, zorder=7, label="clean main set (192)")
            for x, y in cl:
                ax.annotate(f"{y:.2f}", xy=(x, y), xytext=(5, -9), textcoords="offset points", fontsize=7.2,
                            color=INK, ha="left")
        if key == "claims_hold_when_empty":
            ax.axhline(0.10, color=MUTED, lw=0.9, ls=(0, (3, 2)))
            ax.text(84, 0.085, "RL gate: < 0.10", fontsize=6.8, color=MUTED, ha="right", va="top")
            # domain R checkpoint evaluations (192 episodes)
            pts = sorted((int(s), e["R"][key]) for s, e in ck["ckpt"].get("m1a_wn", {}).items()
                         if "R" in e and e["R"].get(key) is not None)
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], ls="none", marker="D", ms=4.2, color=C["m1a_wn"],
                        mfc="white", mew=1.2, label="domain R checkpoints (192, env rebuilds)")
        if ex:
            ax.annotate(f"{ey[-1]:.2f}", xy=(ex[-1], ey[-1]), xytext=(4, 0), textcoords="offset points",
                        fontsize=7.2, color=INK2, va="center")
            ax.annotate(f"{ey[0]:.2f}", xy=(ex[0], ey[0]), xytext=(-2, 9), textcoords="offset points",
                        fontsize=7.2, color=INK2, ha="left")
        ax.set_ylim(*ylim)
        ax.set_xlim(-3, 85)
        ax.set_title(title, fontsize=8.3)
        ax.set_xlabel("GRPO step")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.05), fontsize=7)
    save(fig, "plan_wn_faith.pdf")


def fig_stage1(ck):
    """Real success vs step: RL inside the WAM (v2) against RL in the simulator, from the same clone and executor."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    runs = ck.get("stage1", {}).get("runs", {})
    if not any(runs.get(k, {}).get("evals") for k in C_S1):
        return
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    items = []
    for key in ("sim", "v2"):
        ev = runs.get(key, {}).get("evals", [])
        if not ev:
            continue
        xs, ys = [e["step"] for e in ev], [e["success"] for e in ev]
        ax.plot(xs, ys, color=C_S1[key], lw=1.8, marker="o", ms=3.6, mec="white", mew=0.7)
        stop = " (stopped)" if runs[key].get("status", "").startswith("stopped") else ""
        items.append((xs[-1], ys[-1], f"{runs[key]['label']}, real  {ys[0]:.2f} → {ys[-1]:.2f}{stop}", C_S1[key]))
        im = [(e["step"], e["imagined_success"]) for e in ev if e.get("imagined_success") is not None]
        if im:
            ax.plot([p[0] for p in im], [p[1] for p in im], color=C_S1[key], lw=1.3, ls=(0, (3, 2)), alpha=0.9)
            items.append((im[-1][0], im[-1][1], f"{runs[key]['label']}, imagined  {im[0][1]:.2f} → {im[-1][1]:.2f}",
                          C_S1[key]))
    ax.set_ylim(0.15, 0.75)
    ax.set_xlim(-1, 21)
    ax.set_xticks([0, 10, 20])
    ax.set_xlabel("GRPO step (step 0 = the clone)")
    ax.set_ylabel("success")
    ax.set_title("RL from the clone: in the simulator vs inside the WAM")
    ax.errorbar([1.2], [0.72], yerr=[[0.1], [0.0]], color=MUTED, lw=1.0, capsize=2.5)
    ax.text(1.8, 0.67, "±0.10: noise of one\n96-episode evaluation", fontsize=6.8, color=MUTED, va="center")
    h = [Line2D([], [], color=INK2, lw=1.8, marker="o", ms=3.6, mec="white"),
         Line2D([], [], color=INK2, lw=1.3, ls=(0, (3, 2)))]
    ax.legend(h, ["real, simulator (96)", "imagined (64)"], loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2,
              fontsize=6.8)
    end_labels(ax, items, x_text=22.5, min_gap=0.09)
    save(fig, "plan_stage1.pdf")


# ----------------------------------------------------------------------------- tables and quoted numbers

def _f(v, nd=2):
    return r"\pend{}" if v is None else f"{v:.{nd}f}"


def _get(ck, key, step, what, field="success"):
    e = ck["ckpt"].get(key, {}).get(str(step), {})
    return (e.get(what) or {}).get(field)


def _final(ck, key):
    fins = [int(s) for s, e in ck["ckpt"].get(key, {}).items() if e.get("final")]
    return max(fins) if fins else None


def table_ckpt(inloop, ck):
    """R and LIBERO-PLUS at the checkpoints against the clones; the final checkpoints' full sets."""
    keys = list(RUNS)
    lines = [r"\begin{tabular}{l" + "rrr" * len(keys) + "}", r"\toprule",
             " & " + " & ".join(r"\multicolumn{3}{c}{" + RUNS[k] + "}" for k in keys) + r" \\",
             " ".join(r"\cmidrule(lr){%d-%d}" % (2 + 3 * i, 4 + 3 * i) for i in range(len(keys))),
             "step & " + " & ".join(["main & R & PLUS"] * len(keys)) + r" \\",
             r"\midrule"]
    row = [r"clone (node P)"]
    for k in keys:
        row += [_f(CLONES[k]["main"]), _f(CLONES[k]["R"]), _f(CLONES[k]["plus"])]
    lines.append(" & ".join(row) + r" \\")
    ev_steps = sorted({int(s) for k in keys for s, e in ck["ckpt"].get(k, {}).items() if not e.get("final")})
    for s in ev_steps:
        row = [str(s)]
        for k in keys:
            e = ck["ckpt"].get(k, {}).get(str(s))
            il = _inloop_at(inloop, k, s)
            row.append(r"\textcolor{gray}{%s}" % il if il != "--" else "--")
            if e is None or e.get("final"):
                row += ["--", "--"]        # no checkpoint evaluation at this step (a final one is listed below)
                continue
            row += [_f(_get(ck, k, s, "R")), _f(_get(ck, k, s, "plus"))]
        lines.append(" & ".join(row) + r" \\")
    lines.append(r"\midrule")
    row = ["final"]
    for k in keys:
        fs = _final(ck, k)
        last = inloop["runs"].get(k, {}).get("last_step")
        if fs is None:
            row += [r"\multicolumn{3}{c}{\pend{} (step %s)}" % (last if last is not None else "?")]
            continue
        row += [_f(_get(ck, k, fs, "main")), _f(_get(ck, k, fs, "R")), _f(_get(ck, k, fs, "plus"))]
    lines.append(" & ".join(row) + r" \\")
    row = ["final step"]
    for k in keys:
        fs = _final(ck, k)
        row += [r"\multicolumn{3}{c}{%s}" % (fs if fs is not None else "--")]
    lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_clean(ck):
    """Clean re-evaluation against the same policies measured with env rebuilds (marked with a dagger)."""
    rows = [("recipe clone", "recipe", "clone"), ("M0-answer", "m0a", "clone"), ("M1a", "m1a", "clone"),
            ("M1a-when-needed", "m1a_wn", "clone"), None,
            ("M0-answer, RL", "m0a", "final"), ("M1a, RL", "m1a", "final"), ("M1a-when-needed, RL", "m1a_wn", "final")]
    lines = [r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
             r"& & \multicolumn{2}{c}{main set (192)} & \multicolumn{2}{c}{LIBERO-PLUS (96)} & R (192) & "
             r"\multicolumn{2}{c}{hold claims, main / PLUS} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-7}\cmidrule(lr){8-9}",
             r"Policy & step & clean & \rb & clean & \rb & \rb & clean & \rb \\", r"\midrule"]
    for row in rows:
        if row is None:
            lines.append(r"\midrule")
            continue
        label, key, kind = row
        fs = _final(ck, key) if kind == "final" else 0
        if kind == "clone":
            rb = CLONES[key]
            reb = (rb["main"], rb["plus"], rb["R"], rb.get("claims"), rb.get("plus_claims"))
        else:
            reb = (_get(ck, key, fs, "main"), _get(ck, key, fs, "plus"), _get(ck, key, fs, "R"),
                   _get(ck, key, fs, "main", "claims_hold_when_empty"), _get(ck, key, fs, "plus", "claims_hold_when_empty"))
        cm, cp = _clean(ck, key, kind), _clean(ck, key, kind, "plus")
        cc = (_clean(ck, key, kind, "main", "claims_hold_when_empty"), _clean(ck, key, kind, "plus", "claims_hold_when_empty"))

        def g(v, bold=False):
            return "--" if v is None else (r"\textbf{%.2f}" % v if bold else "%.2f" % v)

        def nr(v):                 # not re-run clean
            return r"\textit{not run}" if v is None else "%.2f" % v
        claims_c = "--" if cc[0] is None else "%.2f / %s" % (cc[0], "--" if cc[1] is None else "%.2f" % cc[1])
        claims_r = "--" if reb[3] is None else "%.2f / %s" % (reb[3], "--" if reb[4] is None else "%.2f" % reb[4])
        lines.append(" & ".join([label, str(fs if fs is not None else "?"), nr(cm), g(reb[0]), nr(cp), g(reb[1]),
                                 g(reb[2]), claims_c, claims_r]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_clean_cats(ck):
    rows = [("recipe clone", "recipe", "clone"), ("M0-answer", "m0a", "clone"), ("M1a", "m1a", "clone"),
            ("M1a-when-needed", "m1a_wn", "clone"), None,
            ("M0-answer, RL", "m0a", "final"), ("M1a, RL", "m1a", "final"), ("M1a-when-needed, RL", "m1a_wn", "final")]
    subs = ["training", "held_out", "pro_positions", "pro_objects", "pro_language"]
    lines = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
             r"Policy & step & training (56) & held out (24) & PRO pos. (56) & PRO obj. (28) & "
             r"PRO lang. (28) & all (192) \\", r"\midrule"]
    for row in rows:
        if row is None:
            lines.append(r"\midrule")
            continue
        label, key, kind = row
        fs = _final(ck, key) if kind == "final" else 0
        vals = [_clean_sub(ck, key, kind, s) for s in subs] + [_clean(ck, key, kind)]
        lines.append(" & ".join([label, str(fs if fs is not None else "?")] +
                                ["--" if v is None else "%.2f" % v for v in vals]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def _inloop_at(inloop, key, step):
    for e in inloop["runs"].get(key, {}).get("eval", []):
        if e["step"] == step and e.get("success") is not None:
            return f"{e['success']:.2f}"
    return "--"


def _clean_at(ck, key, step, field="success"):
    """A clean main-set value at an RL step: the clean re-evaluation (192) at the clone and the final, else round 3's
    clean re-measurement of a checkpoint (96)."""
    if step == 0:
        return _clean(ck, key, "clone", "main", field)
    if step == _final(ck, key):
        return _clean(ck, key, "final", "main", field)
    return (ck.get("round3", {}).get("clean_history", {}).get(key, {}).get(str(step)) or {}).get(field)


def table_faith(inloop, ck):
    run = inloop["runs"].get("m1a_wn")
    if not run:
        return "% no M1a-when-needed run in the cache"
    ro = run["rollout"]
    lines = [r"\begin{tabular}{rrrrrrrrr}", r"\toprule",
             r"& \multicolumn{2}{c}{clean main set} & \multicolumn{3}{c}{in-loop main set (96\rb)} & "
             r"\multicolumn{2}{c}{rollouts, 10 steps before} & R (192\rb) \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-8}\cmidrule(lr){9-9}",
             r"step & success & hold claims & success & hold claims & reason\_frac & hold claims & reason\_frac & "
             r"hold claims \\", r"\midrule"]
    for e in run["eval"]:
        s = e["step"]
        win = [r for r in ro if s - 10 < r["step"] <= s]
        def m(k):
            v = [r[k] for r in win if r.get(k) is not None]
            return _f(sum(v) / len(v)) if v else "--"
        rc = _get(ck, "m1a_wn", s, "R", "claims_hold_when_empty")
        cs, cc = _clean_at(ck, "m1a_wn", s), _clean_at(ck, "m1a_wn", s, "claims_hold_when_empty")
        lines.append(" & ".join([str(s), "--" if cs is None else "%.2f" % cs, "--" if cc is None else "%.2f" % cc,
                                 _f(e.get("success")), _f(e.get("claims_hold_when_empty")),
                                 _f(e.get("reason_frac")), m("claims_hold_when_empty") if s else "--",
                                 m("reason_frac") if s else "--", _f(rc) if rc is not None else "--"]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_stage1(ck):
    """Stage 1's RL runs from the clone with the WAM executor: real (and imagined) evaluations by step."""
    s1 = ck.get("stage1", {})
    runs = s1.get("runs", {})
    subs = ["training", "held_out", "pro_positions", "pro_objects", "pro_language"]
    n = s1.get("subset_episodes", {})
    names = {"training": "train", "held_out": "held out", "pro_positions": "PRO pos.", "pro_objects": "PRO obj.",
             "pro_language": "PRO lang."}
    def tex(s):
        return s.replace("_", r"\_").replace(" x ", r" $\times$ ")
    lines = [r"\begin{tabular}{@{}lrrrrrrrrrrr@{}}", r"\toprule",
             r"& & \multicolumn{8}{c}{real, in the simulator} & \multicolumn{2}{c}{imagined (64)} \\",
             r"\cmidrule(lr){3-10}\cmidrule(lr){11-12}",
             r"Run & step & all (96) & " + " & ".join(f"{names[s]} ({n.get(s, '?')})" for s in subs) +
             r" & budget & grip & success & grip \\", r"\midrule"]
    first = True
    for key, run in runs.items():
        if not first:
            lines.append(r"\midrule")
        first = False
        ev = run.get("evals", [])
        if not ev:
            lines.append(r"%s & \multicolumn{11}{l}{\pend{}: %s; %s (%s)} \\" % (
                run["label"], tex(run["where"]), tex(run["reward"]), tex(run.get("status", ""))))
            continue
        for i, e in enumerate(ev):
            cells = [run["label"] if i == 0 else "", str(e["step"]), _f(e.get("success"))]
            cells += [_f(e.get("subsets", {}).get(s)) for s in subs]
            cells += [_f(e.get("end_budget")), _f(e.get("grip_change_frac"))]
            cells += ["--" if e.get(k) is None else "%.2f" % e[k]
                      for k in ("imagined_success", "imagined_grip_change_frac")]
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_r3(ck):
    """Mid-training round 3: the continued RL runs (pending until their clean evaluations are added)."""
    r3 = ck.get("round3", {})
    lines = [r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{4.4cm}rlrrrrr@{}}", r"\toprule",
             r"& & & \multicolumn{3}{c}{last evaluation, clean main set (96)} & \multicolumn{2}{c}{final, clean} \\",
             r"\cmidrule(lr){4-6}\cmidrule(lr){7-8}",
             r"Run & from step & penalty & step & success & hold claims & main set & LIBERO-PLUS \\", r"\midrule"]
    for run in r3.get("runs", []):
        ev = run.get("evals", [])
        last = ev[-1] if ev else {}
        fin = run.get("final", {})
        src = _clean(ck, run["from_run"], "final") if run["from"] == _final(ck, run["from_run"]) else None
        cells = [run["label"], str(run["from"]) + ("" if src is None else " (%.2f)" % src),
                 "yes" if run.get("penalty") else "no"]
        if not last and not fin:
            cells.append(r"\multicolumn{5}{c}{\pend{} (running)}")
        else:
            cells += [str(last["step"]) if last else "--", _f(last.get("success")),
                      _f(last.get("claims_hold_when_empty")), _f(fin.get("main")), _f(fin.get("plus"))]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def macros(inloop, ck):
    """Numbers the text quotes from the cache: \\newcommand{\\pr<Name>}{value}."""
    m = {}
    def put(name, v, nd=2):
        m[name] = _f(v, nd)
    for k, tag in (("m1a", "Ma"), ("m0a", "Mz"), ("m1a_wn", "Mw")):
        run = inloop["runs"].get(k, {})
        ev = [e for e in run.get("eval", []) if e.get("success") is not None]
        put(f"{tag}StepZero", ev[0]["success"] if ev else None)
        put(f"{tag}LastEval", ev[-1]["success"] if ev else None)
        m[f"{tag}LastEvalStep"] = str(ev[-1]["step"]) if ev else r"\pend{}"
        best = max(ev, key=lambda e: e["success"]) if ev else None
        put(f"{tag}BestEval", best["success"] if best else None)
        m[f"{tag}BestEvalStep"] = str(best["step"]) if best else r"\pend{}"
        m[f"{tag}LastStep"] = str(run.get("last_step", r"\pend{}"))
        fs = _final(ck, k)
        m[f"{tag}FinalStep"] = str(fs) if fs is not None else r"\pend{}"
        for what, wn in (("main", "Main"), ("R", "R"), ("plus", "Plus")):
            put(f"{tag}Final{wn}", _get(ck, k, fs, what) if fs is not None else None)
        for s, word in ((20, "twenty"), (40, "forty"), (60, "sixty"), (80, "eighty")):   # no digits in TeX names
            put(f"{tag}R{word}", _get(ck, k, s, "R"))
            put(f"{tag}Plus{word}", _get(ck, k, s, "plus"))
        for what, wn in (("main", "Main"), ("R", "R"), ("plus", "Plus")):
            put(f"{tag}Clone{wn}", CLONES[k][what])
    wn = inloop["runs"].get("m1a_wn", {})
    ev = [e for e in wn.get("eval", []) if e.get("claims_hold_when_empty") is not None]
    put("MwClaimsFirst", ev[0]["claims_hold_when_empty"] if ev else None)
    put("MwClaimsLast", ev[-1]["claims_hold_when_empty"] if ev else None)
    m["MwClaimsLastStep"] = str(ev[-1]["step"]) if ev else r"\pend{}"
    put("MwReasonFirst", ev[0].get("reason_frac") if ev else None)
    put("MwReasonLast", ev[-1].get("reason_frac") if ev else None)
    # round 3's clean re-measurement of M1a-when-needed's checkpoints (96) against the rebuilt in-loop evaluations
    for s, word in ((40, "forty"), (50, "fifty"), (60, "sixty")):
        e = next((x for x in wn.get("eval", []) if x["step"] == s), {})
        put(f"MwInloop{word}", e.get("success"))
        put(f"MwInloop{word}Claims", e.get("claims_hold_when_empty"))
        h = ck.get("round3", {}).get("clean_history", {}).get("m1a_wn", {}).get(str(s), {})
        put(f"MwHist{word}", h.get("success"))
        put(f"MwHist{word}Claims", h.get("claims_hold_when_empty"))
    ro = [r for r in wn.get("rollout", []) if r.get("claims_hold_when_empty") is not None]
    if len(ro) >= 20:
        put("MwRollClaimsFirst", sum(r["claims_hold_when_empty"] for r in ro[:10]) / 10)
        put("MwRollClaimsLast", sum(r["claims_hold_when_empty"] for r in ro[-10:]) / 10)
    else:
        put("MwRollClaimsFirst", None)
        put("MwRollClaimsLast", None)
    # gains in R over the clone (RL in S, evaluated in R): the best checkpoint and the last one
    for k, tag in (("m1a", "Ma"), ("m0a", "Mz"), ("m1a_wn", "Mw")):
        rs = sorted((int(s), e["R"]["success"]) for s, e in ck["ckpt"].get(k, {}).items() if "R" in e)
        if rs:
            bs, bv = max(rs, key=lambda t: t[1])
            ls, lv = rs[-1]
            m[f"{tag}RBest"] = f"{bv:.2f}"
            m[f"{tag}RBestStep"] = str(bs)
            m[f"{tag}RBestGain"] = f"{round(bv, 2) - CLONES[k]['R']:+.2f}"
            m[f"{tag}RLast"] = f"{lv:.2f}"
            m[f"{tag}RLastStep"] = str(ls)
            m[f"{tag}RLastGain"] = f"{round(lv, 2) - CLONES[k]['R']:+.2f}"
        else:
            for x in ("RBest", "RBestStep", "RBestGain", "RLast", "RLastStep", "RLastGain"):
                m[f"{tag}{x}"] = r"\pend{}"
    # the clean re-evaluation
    for k, tag in (("m1a", "Ma"), ("m0a", "Mz"), ("m1a_wn", "Mw"), ("recipe", "Rc")):
        for kind, kn in (("clone", "Clone"), ("final", "Fin")):
            for what, wn in (("main", "Main"), ("plus", "Plus")):
                put(f"Cl{tag}{kn}{wn}", _clean(ck, k, kind, what))
                put(f"Cl{tag}{kn}{wn}Claims", _clean(ck, k, kind, what, "claims_hold_when_empty"))
                put(f"Cl{tag}{kn}{wn}Reason", _clean(ck, k, kind, what, "reason_frac"))
            for sub, sn in (("training", "Train"), ("held_out", "Held"), ("pro_positions", "Pos"),
                            ("pro_objects", "Obj"), ("pro_language", "Lang")):
                put(f"Cl{tag}{kn}{sn}", _clean_sub(ck, k, kind, sub))
        a, b = _clean(ck, k, "clone"), _clean(ck, k, "final")
        m[f"Cl{tag}Gain"] = f"{round(b, 2) - round(a, 2):+.2f}" if a is not None and b is not None else r"\pend{}"
        a, b = _clean(ck, k, "clone", "plus"), _clean(ck, k, "final", "plus")
        m[f"Cl{tag}PlusGain"] = f"{round(b, 2) - round(a, 2):+.2f}" if a is not None and b is not None else r"\pend{}"
    # the plateau rule: the last 3 in-loop evals' mean against the 3 evals 60 steps earlier
    gains = []
    for k, tag in (("m1a", "Ma"), ("m0a", "Mz"), ("m1a_wn", "Mw")):
        ev = {e["step"]: e["success"] for e in inloop["runs"].get(k, {}).get("eval", []) if e.get("success") is not None}
        st = sorted(ev)
        if len(st) >= 9:
            last = st[-3:]
            early = [x - 60 for x in last]
            if all(x in ev for x in early):
                g = sum(ev[x] for x in last) / 3 - sum(ev[x] for x in early) / 3
                gains.append(g)
                m[f"{tag}PlateauGain"] = f"{g:+.2f}"
                continue
        m[f"{tag}PlateauGain"] = r"\pend{}"
    m["PlateauMin"] = f"{min(gains):+.2f}" if gains else r"\pend{}"
    m["PlateauMax"] = f"{max(gains):+.2f}" if gains else r"\pend{}"
    m["Fetched"] = inloop.get("fetched", "unknown")[:16].replace("T", " ")
    m["CleanFetched"] = (ck.get("clean", {}).get("fetched") or "not fetched")[:16].replace("T", " ")
    return "\n".join(r"\newcommand{\pr%s}{%s}" % (k, v) for k, v in sorted(m.items()))


def write_tables(inloop, ck):
    os.makedirs(TAB, exist_ok=True)
    for name, body in (("plan_rl_ckpt.tex", table_ckpt(inloop, ck)), ("plan_rl_faith.tex", table_faith(inloop, ck)),
                       ("plan_clean.tex", table_clean(ck)), ("plan_clean_cats.tex", table_clean_cats(ck)),
                       ("plan_stage1.tex", table_stage1(ck)), ("plan_r3.tex", table_r3(ck)),
                       ("plan_numbers.tex", macros(inloop, ck))):
        with open(os.path.join(TAB, name), "w") as f:
            f.write(body + "\n")


# ----------------------------------------------------------------------------- build

def figures_and_tables():
    inloop, ck = load()
    style()
    fig_rl_main(inloop, ck)
    fig_wn_faith(inloop, ck)
    fig_stage1(ck)
    write_tables(inloop, ck)


def build():
    figures_and_tables()
    # an empty TEXMFHOME: packages in the user's own tree newer than the installed LaTeX kernel broke the build of
    # the results PDF (array.sty 2026-06 on a 2025-11 format); the same invocation as scripts/make_results_pdf.py
    env = {**os.environ, "TEXMFHOME": tempfile.mkdtemp(prefix="texmf-empty-")}
    pdf = os.path.join(OUT, TEX.replace(".tex", ".pdf"))
    if os.path.exists(pdf):
        os.remove(pdf)                     # a failed run must not leave the previous PDF looking fresh
    for _ in range(2):   # twice: table of contents and references
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", TEX], cwd=OUT,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
        if r.returncode != 0:
            print(r.stdout[-3000:])
            raise SystemExit("pdflatex failed")
    for ext in ("aux", "log", "out", "toc"):
        p = os.path.join(OUT, TEX.replace(".tex", f".{ext}"))
        if os.path.exists(p):
            os.remove(p)
    if not os.path.exists(pdf) or os.path.getsize(pdf) < 10_000:
        raise SystemExit("pdflatex produced no usable PDF")
    print("wrote", os.path.relpath(pdf, ROOT))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true", help="refresh reports/data/plan/*.json from the RL job's outputs")
    ap.add_argument("--runs_uri", default=os.environ.get("PLAN_RUNS_URI"),
                    help="the round-2 RL job's output prefix (s3://...); default $PLAN_RUNS_URI")
    ap.add_argument("--clean_uri", default=os.environ.get("PLAN_CLEAN_URI"),
                    help="the clean re-evaluation job's prefix; default $PLAN_CLEAN_URI, else the RL job's sibling "
                         "mid-r2-clean/")
    ap.add_argument("--figures_only", action="store_true", help="skip pdflatex")
    a = ap.parse_args()
    if a.fetch:
        if not a.runs_uri:
            raise SystemExit("--fetch needs --runs_uri or $PLAN_RUNS_URI")
        fetch(a.runs_uri)
        fetch_clean(a.clean_uri or a.runs_uri.rstrip("/").rsplit("/", 1)[0] + "/mid-r2-clean")
    if a.figures_only:
        figures_and_tables()
    else:
        build()
