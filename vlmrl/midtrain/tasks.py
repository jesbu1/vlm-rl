"""The tasks and demonstrations mid-training may use (the data rules of ``docs/training/midtraining.md``).

* **Held out (never in any training data):** libero_spatial 7-9 and libero_object 7-9 (the VLM's zero-shot tasks),
  every LIBERO-PRO and LIBERO-PLUS suite, and demonstrations 45-49 of every task (the probes').
* **Near-duplicates of held-out tasks, also excluded:** libero_90 52 and 53 ("pick up the milk / orange juice and put
  it in the basket", another scene): the same goal as held-out libero_object 7 and 9.
* **Training tasks:** everything else of the five standard suites: 122 tasks.
"""
from __future__ import annotations

SUITES = {"libero_spatial": 10, "libero_object": 10, "libero_goal": 10, "libero_10": 10, "libero_90": 90}
HELD_OUT = {("libero_spatial", i) for i in (7, 8, 9)} | {("libero_object", i) for i in (7, 8, 9)}
NEAR_DUPLICATES = {("libero_90", 52), ("libero_90", 53)}
RL_TASKS = [("libero_spatial", i) for i in range(7)] + [("libero_object", i) for i in range(7)]
TRAIN_DEMOS = 45                     # demonstrations 0..44; 45-49 stay out for the probes


def training_tasks() -> list[tuple[str, int]]:
    """The 122 mid-training tasks, suite by suite."""
    return [(s, i) for s, n in SUITES.items() for i in range(n) if (s, i) not in HELD_OUT | NEAR_DUPLICATES]


def check_allowed(suite: str, task_id: int, demo: int | None = None) -> None:
    """Raise if a (task, demonstration) may not enter training data."""
    if suite not in SUITES:
        raise ValueError(f"{suite} is not a standard LIBERO training suite (LIBERO-PRO / LIBERO-PLUS are zero-shot)")
    if (suite, int(task_id)) in HELD_OUT | NEAR_DUPLICATES:
        raise ValueError(f"{suite}:{task_id} is held out (or a near-duplicate of a held-out task)")
    if demo is not None and not 0 <= int(demo) < TRAIN_DEMOS:
        raise ValueError(f"demonstration {demo} of {suite}:{task_id} is held out (only 0..{TRAIN_DEMOS - 1})")
