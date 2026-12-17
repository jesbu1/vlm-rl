"""The project's wandb Report: VLM RL on Metaworld ML10 / ML45 (and the PointMaze study before it).

    python scripts/make_project_report.py --draft      # a new unpublished draft, to review
    python scripts/make_project_report.py              # rewrite the live report (REPORT_URL) in place
    python scripts/make_project_report.py --check      # only resolve and print the runs each panel shows

Text comes from scripts/report_notes/*.md (static: rerun to refresh it); every panel queries its runs live. Sections
follow the PDF (reports/vlmrl_results.pdf): summary, setup, the best recipe, PEAR's checkpoint, RL through a learned
world-action model, world-action models on LIBERO, mid-training on LIBERO, code as policy, reasoning without cloning, a
robot-pretrained backbone (Ora-BF16), earlier steps, mazes. Each panel grid answers one question with a few
runs, one line per configuration: a group's run is pinned by ID (the one with the most steps), so restarts never show
twice. Runs affected by since-fixed bugs are not listed.
"""
from __future__ import annotations

import argparse
import os
from datetime import datetime
from urllib.parse import urlparse

import wandb

NOTES = "scripts/report_notes"
MW = "vlm-rl-metaworld"
MAZE = "vlm-rl-pointmaze"
REPORT_URL = ("https://forge.coreweave.com/wandb/tri/vlm-rl-pointmaze/reports/"
              "SmolVLM-256M-learns-procedural-mazes-from-sparse-reward--VmlldzoxODMzMjEwNA==")
WIDTH = "fixed"     # wandb's options: "readable" (narrow), "fixed" (about 3/4 of a wide screen), "fluid" (full)
HELDOUT = {"ML10": ["door-close", "drawer-open", "lever-pull", "shelf-place", "sweep-into"],
           "ML45": ["bin-picking", "box-close", "door-lock", "door-unlock", "hand-insert"]}

# (label, wandb group[, run ID]): a group's longest run unless an ID is given
RECIPE = {
    "ML10": [("4B clone told object + goal, then RL (best)", "metaworld-objgoalclone-q35-ml10"),
             ("4B clone told the object only, then RL", "metaworld-objclone-q35-ml10"),
             ("9B clone told object + goal, then RL", "metaworld-objgoalclone-q35-9b-ml10"),
             ("9B clone, object + goal, a reason before each move", "metaworld-objgoalreasonclone-q35-9b-ml10"),
             ("4B clone, image only, then RL", "metaworld-recipe-q35-ml10-bc400")],
    "ML45": [("4B clone told object + goal, then RL (best)", "metaworld-objgoalclone-q35-ml45"),
             ("4B clone told the object only, then RL", "metaworld-objclone-q35-ml45"),
             ("9B clone told object + goal, then RL", "metaworld-objgoalclone-q35-9b-ml45"),
             ("9B clone, object + goal, a reason before each move", "metaworld-objgoalreasonclone-q35-9b-ml45"),
             ("4B clone, image only, then RL", "metaworld-recipe-q35-ml45-rl2e-6")],
}
PEAR = {
    "ML10": [("RL from PEAR (low effort)", "metaworld-rlpear-low-ml10")],
    "ML45": [("RL from PEAR (low effort)", "metaworld-rlpear-low-ml45"),
             ("continued from step 100: adaptive task sampling", "metaworld-rlpear-adapt-low-ml45"),
             ("continued from step 100: medium reasoning effort", "metaworld-rlpear-medium-ml45")],
}
WAM = {
    "Up to 15 imagined moves per episode (ML10)": [
        ("simulator: RL from the same clone (pref_mw_obj)", "metaworld-objgoalclone-q35-ml10"),
        ("WAM, online: pref_wam_obj", "metaworld-wamrl-ml10"),
        ("WAM, online: pref_wam_obj, WAM refreshed on real episodes", "metaworld-wamrl-live-pref-wam-obj-ml10-refresh"),
        ("WAM, online: action_align", "metaworld-wamrl-live-action-align-ml10"),
        ("WAM, online: pref_vlm_judge", "metaworld-wamrl-live-pref-vlm-judge-ml10"),
        ("WAM, offline: pref_wam_obj", "metaworld-wamrl-offline-pref-wam-obj-ml10"),
        ("WAM, offline: action_align", "metaworld-wamrl-offline-action-align-ml10"),
        ("WAM, offline: pref_vlm_judge", "metaworld-wamrl-offline-pref-vlm-judge-ml10")],
    "One imagined move per episode (ML10, offline starts)": [
        ("one move: pref_wam_obj (collapses)", "metaworld-wamrl-offline-pref-wam-obj-ml10-1step"),
        ("one move: action_align", "metaworld-wamrl-offline-action-align-ml10-1step"),
        ("one move: pref_wam_value (10-task WAM with a value head)", "metaworld-wamrl-offline-pref-wam-value-ml10-1step-value")],
    "The WAM trained on 45 classes (ML10)": [
        ("10-task WAM, online: pref_wam_obj", "metaworld-wamrl-ml10"),
        ("45-class WAM, online: pref_wam_obj", "metaworld-wamrl-live-pref-wam-obj-ml10-big"),
        ("45-class WAM, one move: pref_wam_value", "metaworld-wamrl-offline-pref-wam-value-ml10-1step-value-big")],
}
WAM45 = [("simulator: RL from the same clone (pref_mw_obj)", "metaworld-objgoalclone-q35-ml45"),
         ("45-task WAM, online: pref_wam_obj", "metaworld-wamrl-live-pref-wam-obj-ml45")]
CODE = [("Qwen3.5-9B + skill library (lr 1e-5)", "aspire-code-rl-q35-9b-lib"),
        ("Qwen3.5-9B + skill library, KL 0.05 to the base", "aspire-code-rl-q35-9b-lib-kl"),
        ("Qwen3.5-9B + skill library, lr 2e-6", "aspire-code-rl-q35-9b-lib-lr2e-6"),
        ("Qwen3.5-9B, primitives only", "aspire-code-rl-q35-9b-none"),
        ("Qwen3.5-27B + skill library", "aspire-code-rl-q35-27b-lib")]
XAP = [("X-as-Policies: Qwen3.5-9B", "xap-rl-q35-9b-ml10"),
       ("X-as-Policies: Qwen3.5-27B", "xap-rl-q35-27b-ml10")]
REASON = {
    "ML10": [("9B, short reasoning, object", "metaworld-rlobj-q35-9b-ml10"),
             ("9B, short reasoning, object + goal", "metaworld-rlobjgoal-q35-9b-ml10"),
             ("9B, native thinking (4096 tokens), object + goal", "metaworld-rlthink-q35-9b-ml10")],
    "ML45": [("9B, short reasoning, object", "metaworld-rlobj-q35-9b-ml45"),
             ("9B, short reasoning, object + goal", "metaworld-rlobjgoal-q35-9b-ml45"),
             ("the same, continued from step 140 with 24 groups/step", "metaworld-rlobjgoal24-q35-9b-ml45"),
             ("9B, object, KL 0.05 to the base", "metaworld-rlobjkl-q35-9b-ml45")],
}
ORA = [("Ora-BF16 clone told object + goal, then RL", "metaworld-objgoalclone-ora9b-ml10"),
       ("Qwen3.5-9B clone told object + goal, then RL", "metaworld-objgoalclone-q35-9b-ml10"),
       ("Ora-BF16, RL from the base with short reasoning", "metaworld-rlobjgoal-ora9b-ml10"),
       ("Qwen3.5-9B, RL from the base with short reasoning", "metaworld-rlobjgoal-q35-9b-ml10")]
EARLIER = {
    "ML10": [("image-only clone (400 steps), then RL", "metaworld-recipe-q35-ml10-bc400"),
             ("goal once in text + text history", "metaworld-goalhist-q35-ml10"),
             ("text history, no goal", "metaworld-histonly-q35-ml10"),
             ("states the goal itself, text history", "metaworld-locatehist-q35-ml10"),
             ("RL only, 32 groups/step", "metaworld-rlonly-q35-ml10-g32"),
             ("RL only with short reasoning (4B)", "metaworld-rlreason-q35-ml10")],
    "ML45": [("image-only clone (400 steps), then RL", "metaworld-recipe-q35-ml45-rl2e-6"),
             ("image-only clone (800 steps), then RL", "metaworld-recipe-q35-ml45-bc800"),
             ("goal once in text + text history", "metaworld-goalhist-q35-ml45")],
}
ML1 = {
    "reach": [("Qwen3.5-4B, RL only", "metaworld-q35-v3-lr1e-5", "f1bc2e04"),
              ("Qwen3-VL-4B, cloning then RL", "metaworld-bc2-q3vl4b-reach", "726835b5"),
              ("Gemma 4 E2B, cloning then RL", "metaworld-bc2-gemma4-reach", "d092d258"),
              ("Qwen3-VL-2B, RL only (T 1.6)", "metaworld-reach-q3vl2b-t16", "69f4f4fc")],
    "push": [("100-step clone, then RL", "metaworld-g05-q35-push-bc100", "a80a57d1"),
             ("450 training positions: clone, then RL", "metaworld-g05-q35-push-seeds10", "9f6f5f04"),
             ("450-position clone, RL lr 2e-6", "metaworld-rlfix-push450-lr2e-6")],
}
MAZES = {
    "procgen": [("Qwen3-VL-2B, lr 5e-6", "procgen-fft-v2-diag", "7273b286"),
                ("MiniCPM-V 4.6, lr 1e-6", "procgen-fft-v3-exact", "23055312"),
                ("Gemma 4 E2B, lr 1e-6", "procgen-fft-v2", "3e97482a"),
                ("SmolVLM2-2.2B, lr 5e-6, traj_mean", "procgen-fft-v3-exact-trajmean", "e320a919")],
    "fixed": [("SmolVLM2-500M, UMaze", "smolvlm2-fixed-maze-v1", "da33c51b"),
              ("SmolVLM2-500M, medium", "smolvlm2-fixed-maze-v1", "86e6b888"),
              ("SmolVLM2-2.2B traj_mean, UMaze", "smolvlm2-fixed-maze-v1-trajmean", "73150cd4"),
              ("SmolVLM2-2.2B traj_mean, medium", "smolvlm2-fixed-maze-v1-trajmean", "1eb55355"),
              ("SmolVLM2-2.2B traj_mean + KL, UMaze", "smolvlm2-fixed-maze-v1-trajmean-kl", "f118986b"),
              ("SmolVLM2-2.2B traj_mean + KL, medium", "smolvlm2-fixed-maze-v1-trajmean-kl", "077253d8")],
}
BEST = ("metaworld-objgoalclone-q35-ml10", "ML10, best trained policy")    # its episodes are shown


class Runs:
    """Resolves (label, group[, id]) to a runset pinned to one run: the group's run with the most steps."""

    def __init__(self, entity: str):
        self.api, self.entity, self.cache, self.missing = wandb.Api(), entity, {}, []

    def pick(self, project: str, group: str, run_id: str | None = None):
        key = (project, group, run_id)
        if key not in self.cache:
            runs = [self.api.run(f"{self.entity}/{project}/{run_id}")] if run_id else \
                list(self.api.runs(f"{self.entity}/{project}", filters={"group": group}))
            self.cache[key] = max(runs, key=lambda r: r.summary.get("_step") or -1) if runs else None
            if not runs:
                self.missing.append(key)
        return self.cache[key]

    def runset(self, wr, project: str, item):
        label, group, run_id = (*item, None)[:3]
        run = self.pick(project, group, run_id)
        flt = f"ID in ['{run.id}']" if run is not None else f"Group == '{group}'"
        return wr.Runset(entity=self.entity, project=project, name=label, filters=flt)


def tile(panels, per_row=3, h=8):
    """Lay panels out left to right on the 24-column grid; panels with an explicit layout keep it."""
    import wandb_workspaces.reports.v2 as wr
    per_row = max(1, min(per_row, len(panels)))
    w = 24 // per_row
    for i, p in enumerate(panels):
        if getattr(p, "layout", None) is None or (p.layout.x, p.layout.y, p.layout.w, p.layout.h) == (0, 0, 8, 6):
            p.layout = wr.Layout(x=(i % per_row) * w, y=(i // per_row) * h, w=w, h=h)
    return panels


def note(name: str) -> str:
    return open(os.path.join(NOTES, f"{name}.md")).read()


def build(a) -> str:
    import wandb_workspaces.reports.v2 as wr
    R = Runs(a.entity)
    line = lambda key, title: wr.LinePlot(title=title, x="Step", y=[key], max_runs_to_show=12)

    def mw_panels(bench: str, rollout_title: str = "Training rollouts (sampled, T = 1)"):
        n = {"ML10": 10, "ML45": 45}[bench]
        return [line("eval/train_tasks/success", f"Eval: its {n} training tasks"),
                line("eval/heldout_tasks/success", "Eval: its 5 held-out tasks (zero-shot)"),
                line("rollout/success", rollout_title)]

    def heldout_bar(bench: str):
        return wr.BarPlot(title=f"{bench} held-out tasks, latest eval", orientation="h", max_runs_to_show=12,
                          metrics=[f"eval/heldout_tasks/task/{t}-v3/success" for t in HELDOUT[bench]])

    def grid(project, items, panels):
        return wr.PanelGrid(runsets=[R.runset(wr, project, x) for x in items], panels=tile(panels))

    def per_bench(spec, extra=None):
        out = []
        for bench, items in spec.items():
            out += [wr.H3(bench), grid(MW, items, mw_panels(bench) + ([heldout_bar(bench)] if extra else []))]
        return out

    best = R.runset(wr, MW, (BEST[1], BEST[0]))
    ml1_panels = [line("eval/heldout_positions/success", "Eval: held-out positions"),
                  line("eval/train_positions/success", "Eval: training positions"),
                  line("rollout/success", "Training rollouts (sampled)")]
    maze_sets = {"eval/id_layouts/success": "Training layouts (new start / goal)",
                 "eval/ood_layouts/success": "Held-out 11×11 layouts",
                 "eval/ood_larger/success": "Held-out 15×15 layouts"}
    stamp = datetime.now().strftime("%Y-%m-%d")
    blocks = [
        wr.TableOfContents(),
        wr.H1("Summary"),
        wr.MarkdownBlock(f"_Text as of {stamp}; the panels are live._\n\n" + note("summary")),
        wr.H1("Setup"),
        wr.MarkdownBlock(note("metaworld")),
        wr.H1("The best recipe: clones told the object and goal, then RL"),
        wr.MarkdownBlock("Each clone's curve starts at its post-cloning score (step 0). The image-only clone is the "
                         "earlier recipe; the 9B clones test scale."),
        *per_bench(RECIPE, extra=True),
        wr.H3("Episodes of the best ML10 policy (step slider)"),
        wr.PanelGrid(runsets=[best], panels=[
            wr.MediaBrowser(title="held-out tasks: video", media_keys=["eval/heldout_tasks/episode"], num_columns=1,
                            layout=wr.Layout(x=0, y=0, w=8, h=11)),
            wr.MediaBrowser(title="held-out tasks: transcript", media_keys=["eval/heldout_tasks/transcript"],
                            num_columns=1, layout=wr.Layout(x=8, y=0, w=8, h=11)),
            wr.MediaBrowser(title="training tasks: video", media_keys=["eval/train_tasks/episode"], num_columns=1,
                            layout=wr.Layout(x=16, y=0, w=8, h=11))]),
        wr.H1("Starting from PEAR's 27B checkpoint"),
        wr.MarkdownBlock("`mit-han-lab/Qwen3.8-27B-PEAR` with the same interface and thinking (low reasoning effort), "
                         "LoRA, on 4-GPU L40S lanes. Step 0 is the untrained model; the two ML45 continuations start "
                         "from step 100 of the low-effort run. Reasoning harder at test time (xhigh) adds 0.10–0.17 on "
                         "held-out tasks (see the summary)."),
        *per_bench(PEAR, extra=True),
        wr.H1("RL through a learned world-action model"),
        wr.MarkdownBlock(note("wam")),
        *[b for title, items in WAM.items() for b in
          (wr.H3(title), grid(MW, items, mw_panels("ML10", "Training rollouts (judged by the WAM; simulator for the "
                                                             "simulator run)")))],
        wr.H3("ML45: a WAM trained on ML45's training tasks"),
        grid(MW, WAM45, mw_panels("ML45", "Training rollouts (judged by the WAM; simulator for the simulator run)")),
        wr.H1("World-action models on LIBERO"),
        wr.MarkdownBlock(note("libero")),
        wr.H1("Mid-training the steering VLM on LIBERO"),
        wr.MarkdownBlock(note("midtrain")),
        wr.H1("Code as policy: RL of the code writer"),
        wr.MarkdownBlock(note("code")),
        grid(MW, CODE, mw_panels("ML10", "Training episodes (sampled programs, T = 1)")),
        wr.H3("X-as-Policies: the reply is a program class, no skill library"),
        grid(MW, XAP, mw_panels("ML10", "Training episodes (sampled programs, T = 1)")),
        wr.H1("Reasoning without cloning: RL from the base Qwen3.5-9B"),
        wr.MarkdownBlock("A short reason before each move, camera axes, the scene's conventions, the text history and the "
                         "object's position; no cloning. The held-out gain on ML10 is mostly door-close. Native "
                         "thinking (up to 4096 tokens) mostly never finishes a reply."),
        *per_bench(REASON),
        wr.H1("A robot-pretrained backbone: Ora-BF16 (closed)"),
        wr.MarkdownBlock("Amazon FAR's Ora-BF16 is Qwen3.5-9B mid-trained on robot experience, a drop-in for the 9B "
                         "(`policy=ora_9b_lora_mlp`). Both 9B recipes on ML10, matched to the Qwen3.5-9B runs and "
                         "stopped by a step-60 decision rule. At step 60, training / held-out: the Ora clone 0.88 / 0.22 "
                         "against Qwen3.5-9B's 0.92 / 0.31 (200 + 100 episodes); RL from the base 0.14 / 0.18 against "
                         "0.20 / 0.33 (100 + 100). Qwen3.5 stays the backbone."),
        grid(MW, ORA, mw_panels("ML10")),
        wr.H1("Earlier steps"),
        wr.MarkdownBlock(note("earlier")),
        *per_bench(EARLIER),
        wr.H3("Single task (ML1): reach"),
        grid(MW, ML1["reach"], ml1_panels),
        wr.H3("Single task (ML1): push"),
        grid(MW, ML1["push"], ml1_panels),
        wr.H1("PointMaze"),
        wr.MarkdownBlock(note("mazes")),
        wr.H3("Procedural mazes, 40 steps"),
        grid(MAZE, MAZES["procgen"], [line(k, t) for k, t in maze_sets.items()]),
        wr.H3("Single fixed mazes, 100 steps"),
        grid(MAZE, MAZES["fixed"], [line("eval/success", "Eval success"), line("rollout/success", "Training rollouts"),
                                    line("rollout/resp_chars", "Reply length (chars)")]),
    ]
    if R.missing:
        print("groups with no runs (their panels fall back to the group filter):", R.missing)
    if a.check:
        for (project, group, run_id), run in sorted(R.cache.items()):
            print(f"{project:18s} {group:48s} {run.id if run else '-':10s} step {run.summary.get('_step') if run else '-'}")
        return "checked"
    report = wr.Report(entity=a.entity, project=a.project, title=a.title, blocks=blocks, width=WIDTH,
                       description="VLM RL on Metaworld ML10 / ML45 with as little engineering as possible: what "
                                   "works, what doesn't, and what is running. Panels are live.")
    if a.url:
        old = wr.Report.from_url(a.url.replace("/wandb/", "/", 1))  # from_url wants entity/project/reports/name
        old.blocks, old.title, old.description = report.blocks, report.title, report.description
        old.width = WIDTH
        report = old
    report.save(draft=a.draft)
    # Report.url drops the app URL's path prefix (e.g. https://forge.coreweave.com/wandb/), so rebuild it
    from wandb_workspaces._graphql import get_app_url
    return get_app_url(wandb.Api()).rstrip("/") + urlparse(report.url).path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entity", default=os.environ.get("WANDB_ENTITY", "tri"),
                    help="wandb entity of the runs and the report (default: $WANDB_ENTITY or tri)")
    ap.add_argument("--project", default=MAZE, help="project the report lives in")
    ap.add_argument("--title", default="VLM RL on Metaworld ML10 and ML45: what works, what does not, what is running")
    ap.add_argument("--url", default=None,
                    help="report to update in place (default: REPORT_URL, or a new report with --draft; '' = new)")
    ap.add_argument("--draft", action="store_true",
                    help="save as a new unpublished draft (never over the live report unless --url is given)")
    ap.add_argument("--check", action="store_true", help="resolve the runs and print them; no report is saved")
    a = ap.parse_args()
    if a.url is None:   # a draft is a separate report; only an explicit --url targets an existing one
        a.url = "" if a.draft or a.entity != "tri" else REPORT_URL     # someone else's entity: a new report
    print(build(a))


if __name__ == "__main__":
    main()
