# ASPIRE: code as policy on Metaworld

[ASPIRE](https://github.com/NVlabs/ASPIRE) (NVIDIA, [arXiv:2607.00272](https://arxiv.org/abs/2607.00272)) replaces a
policy network by programs: a coding agent writes a Python program per task against a primitive API, runs it in the
simulator, reads the recorded traces, repairs the program, and promotes what works into a library of validated skills
that later tasks (and unseen ones) reuse. It trains no weights ("skill refinement instead of gradient descent") and
relies on a frontier coding agent. It ships LIBERO-Pro, Robosuite, BEHAVIOR-1K and real-robot integrations, not
Metaworld.

This page covers the Metaworld integration, ASPIRE's own loop on ML10 run by a frontier coding agent, and RL on an open
code-writing model (`env=metaworld_code`), compared with the turn-by-turn VLM policies of the rest of this repo.

## The integration

| File | What |
|---|---|
| `vlmrl/harness/aspire_metaworld.py` | the primitive API, ASPIRE's program rules, the sandboxed runner, traces, the batch / serve / send CLI |
| `vlmrl/harness/metaworld_skills.py` | the skill library (written by the coding agent; executed into every program) |
| `vlmrl/envs/metaworld_code.py` | the one-turn env for RL on the code writer (`env=metaworld_code`) |
| `vlmrl/harness/fakes.py` | a point-mass stand-in for Metaworld, for CPU tests |
| `examples/aspire_metaworld/` | the agent's selected programs, the library one-liners, the zero-shot held-out programs |
| `reports/data/aspire_campaign.json` | every number of the frontier-agent loop |

Only ASPIRE's program contract (the AST rules and builtins of its `cap_harness/runtime.py`, Apache-2.0) and the shape of
its run artifacts are vendored; its perception / grasping / IK services are not needed, because Metaworld's own
observation has the positions.

### The primitive API

Positions are `Vec3` in centimetres in the camera-aligned frame of `MetaWorldVecEnv(action_frame="camera")` (+x right in
the corner camera's image, +y away from the camera, +z up; a rotation of Metaworld's frame about z, so positions are
absolute).

| Call | Returns |
|---|---|
| `get_task_context()` | `.language`: the instruction |
| `get_observation()` | `.hand`, `.object` (the task's first object: Metaworld's observation), `.goal` (the task's goal position: what `goal_text` gives the VLM), `.gripper_opening`, `.gripper_closed`, `.steps_used`, `.steps_left` |
| `move_to(target, grip=None)` | moves the hand there in legs of at most 10 cm with our waypoint controller (gain 0.5, the VLM's), `grip` "open" / "close" first; stops when blocked. `MoveResult(ok, status, hand, object, gripper_opening, steps)` |
| `move_by(delta, grip=None)` | the same, relative |
| `open_gripper()`, `close_gripper()` | the hand stays put |

No per-task code: every task gets the same primitives. The episode ends by itself on Metaworld's success or at its
500-step path limit (the binding limit for the VLM too: 15 turns of up to 40 steps).

### How programs run

`run_program` validates the program (only `import math`; no names or attributes starting with `_`; no classes, `with`,
`global`, bare `except`, `eval`, `getattr`, `str.format`), executes the skill library and then the program into one
namespace with safe builtins, and raises an uncatchable `EpisodeEnd` inside the program when the episode ends. Programs
run in `ProgramPool` worker subprocesses (persistent, a minimal environment without credentials), each with a
`SIGALRM` time limit and a kill after a grace period. A rejected, crashing or timed-out program is `invalid`.

### Traces

What ASPIRE's debugging loop reads, per episode (`TraceRecorder`): `outcome.json` (program_ok, task_success,
termination_reason, the error with its program line, simulator steps, the object's distance to the goal at the start and
the end), `program.py`, `events.jsonl` (every API call with the hand and object before and after, the status and the
steps it used), `result.json` (the program's `result`, its stdout), `keyframes/*.png` (the camera after each motion call)
and `sheet.png` (all keyframes on one image).

```bash
# a batch: spec.json lists runs = program x task x variations
python -m vlmrl.harness.aspire_metaworld run --spec batch/spec.json --out traces/ --workers 14
# a remote simulator host serves an inbox (a dir or an s3:// prefix); the agent sends batches to it
python -m vlmrl.harness.aspire_metaworld serve --inbox <uri>/inbox --outbox <uri>/outbox --hours 12
python -m vlmrl.harness.aspire_metaworld send --batch batch/ --inbox <uri>/inbox --outbox <uri>/outbox --dest traces/
```

A batch of 100 episodes took 1–10 s on a 16-vCPU Batch job; the round trip from the agent's laptop through S3 was ~20 s.

## ASPIRE's loop on ML10, run by a frontier coding agent

Claude Opus 5.5 played ASPIRE's coding agent, following its `iterative-debugging` skill files on ML10's 10 training
tasks and their training variations only: development variations 0–9, unseen-check 10–14, and a held-out "Stage 2" of
variations 15–49 (35 per task) run once by the coordinator on the selected program. Stage 0 was a scene snapshot per
task (the task language, positions and the start frame); v00 is the program written from it; then failures were grouped
by mode and fixed, every version scored on all development variations, within ASPIRE's budget (3 versions per mode, 8
per task).

| Task | Development variations by version | Unseen check | Stage 2, v00 → selected |
|---|---|---|---|
| reach | v00 10/10 | 5/5 | 34/35 → 34/35 |
| push | v00 10/10 | 5/5 | 35/35 |
| pick-place | v00 10/10 | 5/5 | 35/35 |
| door-open | v00 6/10, v01 0/10, **v02 10/10**, v03 9/10 | 5/5 | 23/35 → **35/35** |
| drawer-close | v00 10/10 | 5/5 | 35/35 |
| button-press-topdown | v00 10/10 | 5/5 | 35/35 |
| peg-insert-side | v00 8/10, v01 6/10, **v02 9/10**, v03 9/10 | 4/5 | 25/35 → **30/35** |
| window-open | v00 10/10 | 5/5 | 34/35 |
| sweep | v00 10/10 | 5/5 | 35/35 |
| basketball | v00 10/10 | 5/5 | 35/35 |
| **mean** | | | **0.93 → 0.98** |

Told where the object and the goal are, eight of the ten tasks were solved by the first program. The two that needed
debugging:

- **door-open** (execution / budget): v00 spent 110–180 steps on a blocked descent in front of the handle and pulled in
  short chords, which stalled or slipped off. Short re-anchored pulls (v01) were too weak. v02 comes onto the handle
  from above-front and pulls with one long move toward the goal: the controller keeps pushing while the door resists.
- **peg-insert-side** (task predicate, grasp retention): the held peg hangs 2–3 cm below the hand, so aligning the hand
  with the hole put the peg into the box face (v01); v02 aligns the *object* (hand = target + hand − object). The
  remaining misses are approaches more than ~25° off the hole's axis, which no observation exposes.

### The skill library

`vlmrl/harness/metaworld_skills.py`, extracted from the selected programs. Each function was promoted only after a
program that uses it alone re-solved its source task (ASPIRE's verifier gate: at least 4 of 5 development variations;
all were 5/5). These one-line library programs then scored 0.98 on the Stage-2 variations (`examples/aspire_metaworld/ml10_train_library/`).

| Function | Pattern | Evidence (Stage 2) |
|---|---|---|
| `pick_up(obj, lift_by)` | open, above, down to 1 cm over the object, close, lift; returns hand − object | push, pick-place, sweep, basketball 35/35 |
| `carry_to(target, offset)` | the held *object* to target, in ≤ 6 cm hops (one long fast move shook a peg loose) | peg-insert-side |
| `pick_and_place(obj, target, release=False)` | pick, lift over both, carry, lower onto the target | pick-place, push, sweep, basketball 35/35 |
| `push_to(obj, target)` | stand off behind the part, push through along obj → target at its height | drawer-close 35/35, window-open 34/35 |
| `press_down(obj, target_z)` | closed gripper, from above, down past the pressed height | button-press-topdown 35/35 |
| `pull_to(handle, target)` | onto the handle from above-front, grip, one long pull, re-anchored pulls | door-open 35/35 |
| `insert_held(hole, axis, offset)` | line the object up along an axis out of the hole, push in | peg-insert-side 30/35 |
| `unit_xy`, `is_holding` | helpers | |

### Held-out tasks, zero-shot

A fresh agent (Claude Opus 5.5, no access to the training programs or traces) wrote one program per held-out ML10 task
from its instruction, the API doc and the library, with no rollouts on those tasks; each program was then run once on
the task's 50 test variations. It reported drawing on its own prior knowledge of Metaworld for a few offsets.

| drawer-open | door-close | shelf-place | sweep-into | lever-pull | mean |
|---|---|---|---|---|---|
| 50/50 | 50/50 | 12/50 | 50/50 | 0/50 | **0.65** |

drawer-open, door-close and sweep-into map onto library skills (`pull_to`, a `push_to`-style push, `pick_and_place`);
shelf-place (a shelf in the way) and lever-pull (no lever skill: a hand-written arc push that never engaged) are what
the library cannot teach yet. For comparison, the best turn-by-turn VLM (Qwen3.5-4B, cloned + RL, told the object and
the goal) scores 0.99 / 0.38 on ML10's training / held-out tasks, and PEAR's 27B checkpoint 0.24 / 0.37 untrained.

**Cost:** about 15 minutes of agent time from the first scene snapshot to the verified library (9 batches, 780 training
episodes of which 420 were the Stage-2 measurement), plus 15 minutes for the held-out programs; the simulator was one
1-GPU Batch job.

## Open models writing the program (zero-shot baselines)

`scripts/probe_code_writer.sh <model> <out> <library> "greedy sample think"`: vLLM plus `scripts/probe_zero_shot.py` on
`env=metaworld_code`, 100 training-task and 100 held-out episodes per row (greedy T 0 and sampled T 1.0 at 2048 tokens;
thinking at T 0.6, 8192 tokens). Numbers in `reports/data/aspire_probes.json` once collected.

| Model | Library | greedy (train / held-out) | sample | think |
|---|---|---|---|---|
| Qwen3.5-27B | yes | **0.90 / 0.79** | 0.87 / 0.72 | 0.93 / 0.78 |
| Qwen3.5-27B | no | 0.60 / 0.55 | 0.35 / 0.34 | running |
| Qwen3.5-9B | yes / no | rerun after the fix below | | |

27B with the library: every training task but basketball (0.40) and peg-insert-side (0.73) at 0.9-1.0; held-out
door-close, drawer-open, sweep-into 1.0, shelf-place 0.85, lever-pull 0.0. Without the library it fails peg-insert-side
and sweep (0.0) and pushes poorly (0.20). Before the harness fix, Qwen3.5-9B's programs were 99-100% invalid: they end with
`if __name__ == "__main__": main()`, which the underscore rule rejected (reading `__name__` is now allowed), and a
top-level `return` raised at compile time and ended the probe (now a rejected program).

## RL on the code writer

`configs/sweeps/aspire_code_rl_27b.yaml` (Qwen3.5-27B, LoRA on the MLPs split over two GPUs, vLLM TP2; 4-GPU lanes) and
`configs/sweeps/aspire_code_rl.yaml` (Qwen3.5-9B, 2-GPU lanes): GRPO on `pref_mw_obj` over ML10's training tasks, held-out
tasks zero-shot in the evals (100 episodes per set, greedy, every 10 steps), lr 1e-5, temperature 1.0, up to 300 steps
with the plateau rule after step 120. The 27B run with the library started on 2026-12-12; results pending.
