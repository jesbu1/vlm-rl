# X-as-Policies on Metaworld: policy code, evolution, and RL on the code writer

[X-as-Policies](https://github.com/google-research/x-as-policies) (package `x_harness`, Apache-2.0) has a VLM write
compact **policy code** (`class Program` with `set_task` / `get_action` / `update_step`) that drives a robot in closed
loop through motion primitives, perception tools and, optionally, a base policy; its "pre-test evolution" improves the
code on training seeds, then freezes it. It ships no Metaworld adapter. This page covers ours, the baselines it gives,
and RL (GRPO) on the code writer with our trainer.

## The integration

| File | What |
|---|---|
| `vlmrl/harness/xap_metaworld.py` | Metaworld as an `x_harness` benchmark (`"metaworld"`): the facts text, the action contract, `MetaWorldEpisode`, `MetaWorldBenchmark`, the optional base policy (`WAMPolicy`), `run_program` (one episode of one program) and `local_vlm` (the harness's client for our vLLM servers) |
| `vlmrl/harness/runner.py` | `WorkerPool`: episodes in fresh worker interpreters, each under a hard timeout; a dead or killed worker is replaced |
| `vlmrl/envs/xap.py` | `env=xap_metaworld`: program writing as a one-turn env bundle for the trainer |
| `scripts/xap_evolve.py` | the harness's own `EvolutionLoop` per training task, zero-shot programs for held-out tasks, and the evaluation of both on the trainer's eval episodes |
| `configs/task/xap_metaworld.yaml`, `configs/experiment/xap_metaworld_ml{10,45}.yaml`, `configs/sweeps/xap_metaworld.yaml` | presets |

`x_harness` is installed from a pinned commit (`pip install -e .[xap]`; numpy is its only dependency); nothing of it is
copied here. Its tests skip without it (`tests/test_xap.py`, with a point-mass stand-in for Metaworld; the real
Metaworld test runs in the image).

### What a program sees and does

Positions are centimetres in the camera-aligned frame of our turn-by-turn interface (`action_frame=camera`: +x right
in the corner camera's image, +y away from the camera along the table, +z up). Every observation:

```python
obs = {"tcp": {"xyz": [x, y, z], "gripper_opening": 0.3..1, "gripper_command": 1.0 | -1.0},
       "scene_graph": {"objects": [{"id": 0, "label": "object", "xyz": [x, y, z]}, ...], "relations": []},
       "goal": {"xyz": [x, y, z]},           # the first observation only (what set_task receives)
       "controls": ["move", "gripper", "done"], "remaining_steps": n, "env_step": t}
```

The object is Metaworld's own observation (the task's first object; a second one for the three tasks that have it),
the goal is the one fact the ML benchmarks hide and our best turn-by-turn recipe states at the start (`goal_text`). No
images are rendered and `vision` has no tools: the facts say so.

| Control | Effect |
|---|---|
| `{"control": "move", "xyz": [x, y, z], "gripper"?: g}` | our waypoint controller (`MetaWorldVecEnv`, gain 0.5) moves the hand straight to xyz: `reached` within 0.5 cm, `blocked` when it stops moving, `step_cap` after 150 env steps |
| `{"control": "gripper", "value": g}` | g > 0 opens, g < 0 closes (about 12 env steps) |
| `{"control": "policy", "instruction": s, "steps": n}` | only with a base policy bound (`env_kwargs.base_policy={kind: wam, checkpoint: ...}`): the Metaworld WAM's policy makes n moves of up to 10 cm (40 env steps each) |
| `{"control": "done"}` | ends the episode (a failure unless it already succeeded) |

An episode ends on Metaworld's success check (after every env step), at its 500-step limit, or on `done`. The prompt
is `x_harness.harness.context.build_context` (the program contract, allowed imports, our facts, vision, the task and
its one-line instruction) plus the harness's first-draft request; `scripts/xap_evolve.py` and the trainer send the same
text.

### How programs run

`run_program` builds an `x_harness.ProgramHost` (the harness's static audit: allowed imports only, no file / process /
network names, no dunder access; guarded builtins; per-call deadlines of 5 s for loading and `set_task`, 2 s for
`get_action` / `update_step`, 30 s of the program's own time per episode) and runs `x_harness.run_episode`. Every
episode runs in a `WorkerPool` subprocess (a fresh interpreter, one episode at a time on its main thread so the
SIGALRM deadlines work, 8 GB address-space cap, a 120 s hard timeout after which the worker is killed). Without
rendering an episode takes 0.05 to 0.5 s.

| Outcome | Counts as |
|---|---|
| success / step limit / `done` | a valid episode |
| no `python` block, or the audit refuses the source | an invalid reply (`parse_action` returns None) |
| the program raises, overruns a deadline, or sends an action the contract refuses (`program_error`) | invalid (`info["invalid"]`; the rollout ends it as `"invalid"`) |
| the worker is killed at the hard timeout | invalid |
| the worker dies twice on the same episode, or a simulator error | retried once, then raised (never scored) |

Invalid episodes keep no Metaworld measures, so under `pref_mw_obj` every invalid reply ranks below every valid one
and ties with the others.

## Running it

**Zero-shot** (any model; vLLM only, no trainer copy), the same eval episodes as the trainer:

```bash
ENABLE_LORA=0 scripts/launch_vllm.sh Qwen/Qwen3.5-9B 8011 0 &
python scripts/probe_zero_shot.py --model Qwen/Qwen3.5-9B --vllm_url http://localhost:8011 --env xap_metaworld \
    --env_kwargs '{"benchmark": "ML10"}' --sets train_tasks=train:100,heldout_tasks=test:100 \
    --max_new_tokens 4096 --temperature 0 --on_invalid terminate --out runs/xap_zeroshot/q35-9b-ml10
```

**Pre-test evolution** (training tasks; held-out tasks zero-shot):

```bash
python scripts/xap_evolve.py --model Qwen/Qwen3.5-9B --vllm_url http://localhost:8011 --benchmark ML10 --rounds 8 \
    --out runs/xap_evolve/q35-9b-ml10 --sets train_tasks=train:100,heldout_tasks=test:100 [--skill_cards]
```

**RL on the code writer** (2 GPUs: trainer + vLLM):

```bash
python scripts/sweep.py configs/sweeps/xap_metaworld.yaml --lanes 1 --only 'xap_metaworld_ml10' \
    --set policy=qwen35_9b_lora_mlp --group xap-rl-q35-9b-ml10
```

## Results

All numbers are success rates on the trainer's eval episodes (`TaskSampler` eval samplers with `rng(10_000 + seed)`):
ML10 100 training-task episodes (the training tasks' variations, about 10 per task) and 100 held-out-task episodes
(about 20 per task); ML45 135 / 100. Held-out tasks are zero-shot everywhere: nothing is run on them before their
evaluation.

### Reference: hand-written generic programs

One program for every task, no per-task code (`scripts/xap_evolve.py --eval_program`). They show how much the
interface itself gives away: with the object and the goal positions, "grab the object and carry it to the goal" solves
most tasks.

| Program (all tasks) | ML10 training | ML10 held-out | ML45 training | ML45 held-out |
|---|---|---|---|---|
| `grab_and_carry`: open, hover 10 cm above the object, descend, close, lift, carry over the goal, lower | **0.70** | **0.61** (door-close 1.0, sweep-into 1.0, shelf-place 0.90, lever-pull 0.17, drawer-open 0) | 0.54 | 0.50 (hand-insert 0.94, box-close 0.82) |
| `push_through`: close the gripper, go 1.5x the object-to-goal offset behind the object, push 1.5x past it | 0.45 | 0.34 (door-close 1.0, lever-pull 0.61) | | |
| `reach_goal`: move the hand to the goal | 0.18 | 0.31 (door-close 1.0, lever-pull 0.28) | 0.26 | 0.03 |

### Zero-shot code writers

Qwen3.5 served by vLLM, no thinking unless noted, 4096 new tokens (`scripts/probe_zero_shot.py --env xap_metaworld`).
Greedy decoding writes, in effect, one program per task (the prompt is per task); T = 1 samples a program per episode
(what RL starts from). Invalid = no program the audit accepts (mostly replies cut off at 4096 tokens), or a program
that raised, overran a deadline or sent an action the contract refuses.

| Code writer | ML10 training | ML10 held-out | invalid | ML45 training | ML45 held-out |
|---|---|---|---|---|---|
| Qwen3.5-4B, greedy | 0.09 | 0.20 (door-close 0.74, lever-pull 0.17) | 0.60 / 0.44 | 0.13 | 0.03 |
| Qwen3.5-4B, T = 1 | 0.08 | 0.04 | 0.81 / 0.86 | | |
| Qwen3.5-4B, thinking (T = 0.6, 16k tokens) | 0.06 | 0.04 | 0.62 / 0.64 | | |
| Qwen3.5-9B, greedy | 0.14 (reach 0.8, drawer-close 0.5) | 0.13 (door-close 0.52) | 0.50 / 0.60 | 0.12 | 0.01 |
| Qwen3.5-9B, T = 1 | 0.05 | 0.05 | 0.80 / 0.79 | | |
| Qwen3.5-9B, thinking (T = 0.6, 16k tokens) | 0.14 | 0.09 | 0.47 / 0.52 | | |
| **Qwen3.5-27B, greedy** | **0.52** | **0.50** | 0.03 / 0.16 | **0.41** | **0.46** (door-lock 0.72, hand-insert 0.65, box-close 0.50, bin-picking 0.39) |
| Qwen3.5-27B, T = 1 | 0.41 | 0.41 | 0.27 / 0.24 | | |

Qwen3.5-27B greedy, per task. Training: reach 1.0, door-open 0.93, drawer-close 0.88, button-press-topdown 0.77,
pick-place 0.57, window-open 0.57, peg-insert-side 0.18, push 0.10, sweep 0.10, basketball 0. Held-out: shelf-place
0.80, drawer-open 0.77, door-close 0.65, lever-pull 0.06, sweep-into 0.06. Its held-out 0.50 is above the best
turn-by-turn policy (0.38) and PEAR's 27B checkpoint (0.37 untrained, 0.49 after RL at xhigh effort), but below the
10-line `grab_and_carry` program (0.61). The small models' programs mostly fail on their own: `get_action` reading an
`obs` it never stored, indexing a list with a string, or rationales that run to the token limit. Thinking does not help
at this scale.

A greedy program is one sample per task: a task's score is close to all or nothing, and two greedy runs of the same
model can disagree on a task (27B shelf-place 0.80 here, 0 in the evolution job's draft below; vLLM's greedy decoding
is not bit-exact). Compare sets, not single tasks.

### After X-as-Policies' pre-test evolution

`scripts/xap_evolve.py`: the harness's `EvolutionLoop` on each training task, 8 rounds on the 10 training seeds (the
training tasks' training variations; held-out tasks have none), its four-part selection gate, the model sampled at
T = 0.7 (top-p 0.95), then frozen. Held-out tasks get the harness's first draft for their instruction (greedy) and
nothing else. Every program then runs on the eval episodes above.

| Code writer | ML10 training: first draft -> evolved | ML10 held-out (zero-shot draft) | Model calls / tokens (in, out) / time |
|---|---|---|---|
| Qwen3.5-9B | 0.17 -> **0.57** (button-press-topdown, drawer-close, pick-place, push, reach, window-open 1.0; basketball 0.2) | 0.00 | 56 / 247k, 156k / 15 min |
| Qwen3.5-27B | 0.60 -> **0.71** (button-press-topdown, door-open, drawer-close, pick-place, reach, window-open 1.0; push 0.8, sweep 0.3, peg-insert-side 0.09) | 0.53 (door-close 1.0, drawer-open 1.0, lever-pull 0.28, sweep-into 0.18) | 43 / 203k, 117k / 28 min |

Evolution does what it is built for: on the tasks it may run, it fixes most failures in one or two rounds (window-open
0 -> 1.0 after one revision for 27B; push 0 -> 1.0 in four for 9B). It changes nothing on held-out tasks, by
design. With `--skill_cards` the programs may export helper functions to the held-out tasks' prompts; none of them did,
so the held-out programs with cards are the plain ones.

RESULTS_PENDING
