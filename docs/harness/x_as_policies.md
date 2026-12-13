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
| Qwen3.5-27B on **ML45** | 0.44 -> **0.70** (28 of 45 tasks at 1.0, 13 at 0) | 0.49 (hand-insert 0.94, door-lock 0.89, door-unlock 0.85, bin-picking 0, box-close 0); with skill cards 0.32 | 224 / 1.12M, 626k / 96 min |

Evolution does what it is built for: on the tasks it may run, it fixes most failures in one or two rounds (window-open
0 -> 1.0 after one revision for 27B; push 0 -> 1.0 in four for 9B). It changes nothing on held-out tasks, by
design. With `--skill_cards` the programs may export helper functions to the held-out tasks' prompts. On ML10 none did; on
ML45 the evolved programs exported 4 functions (`find_object_position`, `safe_approach`, ...) and 7 notes, and the
held-out programs written with them did worse (0.32 vs 0.49: bin-picking 0 -> 0.78, but door-lock, door-unlock and
hand-insert fell to 0.15-0.28).

**With the WAM as base policy** (`--base_policy '{"kind": "wam", ...}'`, the ML10 WAM, 27B): the gate's fourth part scores
the policy-alone wrapper (`{"control": "policy", ...}` until the episode ends). On the training seeds it solves 88 of
100 episodes (the WAM's own 0.86), and evolution starts from it on 6 of the 10 tasks (sweep and window-open: wrapper 10
/ 10, the model's draft 0 / 10); peg-insert-side goes 6 -> 9 and pick-place 9 -> 10 in later rounds. On the eval episodes the evolved programs score **0.95** on the training tasks (drafts 0.45; basketball
0.8, push 0.7, the other eight 1.0), above the WAM alone (0.86) and evolution without it (0.71). The held-out
programs, written zero-shot with the policy control available, score 0.49 (door-close and drawer-open 1.0, lever-pull
0.22): the WAM's own held-out skill is 0.15, so there is little for a program to orchestrate there. 41 model calls
(120k / 114k tokens), 26 min; with the WAM on the CPU a policy-heavy candidate took hours to score, so it runs on the
GPU next to vLLM (`--max-num-seqs 64` at 0.7 GPU memory).

### RL on the code writer

GRPO with our trainer (`configs/sweeps/xap_metaworld.yaml`, `experiment=xap_metaworld_ml10`): each rollout is one
program for the group's start state, run as one episode; `pref_mw_obj` (valid, then success, then the object >= 1 cm
closer to its goal, then the dense reward); groups of 8 at T = 1; 4096 new tokens; LoRA rank 64 on the MLPs;
`loss_agg=traj_mean`; training variations from 10 benchmark seeds; evals greedy every 10 steps on the eval episodes above.
Qwen3.5-9B: 16 groups per step, lr 1e-5, 2 GPUs. Qwen3.5-27B: 8 groups per step, lr 5e-6, 4 GPUs (trainer on two,
vLLM tensor-parallel on two).

![RL curves](../assets/xap/rl_curves_ml10.png)

| Step | 9B training | 9B held-out | 27B training | 27B held-out |
|---|---|---|---|---|
| 0 (zero-shot) | 0.12 | 0.19 | 0.51 | 0.56 |
| 10 | 0.25 | 0.20 | 0.54 | 0.43 |
| 20 | 0.25 | 0.29 | 0.61 | 0.44 |
| 30 | 0.19 | 0.42 | 0.65 | 0.52 |
| 40 | 0.31 | 0.33 | 0.58 | 0.57 |
| 50 | 0.40 | 0.35 | 0.56 | 0.46 |
| 60 | 0.55 | 0.49 | | |
| 70 | 0.59 | 0.50 | | |
| 80 | **0.62** | **0.62** | | |
| 90 | 0.62 | 0.58 | | |

Both runs were still going when this was written (capped at 300 steps; resumable). The 9B's 3-eval means rose to
0.61 training / 0.57 held-out by step 90 (0.23 / 0.30 over steps 10-30); the plateau rule applies from step 120.
The 27B's 3-eval means at step 50 are 0.60 / 0.52, against 0.51 / 0.56 at step 0: training tasks up a little,
held-out flat.

**What RL changed.** The 9B code writer started with half its replies invalid (rationales that ran past 4096 tokens,
`get_action` reading an `obs` it never stored) and RL first removed those (invalid 0.76 -> 0.06 of rollouts by step 45;
replies 13.8k -> 6.3k characters by step 30, then back to ~12k with longer rationales). Its programs then converged on
the generic strategy the reference programs show: move to the object, close the gripper, carry it to the goal (or, for
doors and buttons, move to the goal). That strategy transfers: at step 80 the held-out tasks score door-close 1.0,
sweep-into 1.0, shelf-place 0.90, lever-pull 0.22, drawer-open 0, the same 0.61-0.62 as the hand-written
`grab_and_carry`. A program it writes at step 60 for door-close (held-out), whole:

```python
class Program:
    def __init__(self):
        self.goal_xyz = None
        self.obj_xyz = None
        self.phase = 0  # 0: approach, 1: grasp, 2: push

    def set_task(self, instruction, obs, vision):
        self.goal_xyz = obs["goal"]["xyz"]
        objects = obs["scene_graph"]["objects"]
        self.obj_xyz = objects[0]["xyz"] if objects else [0.0, 0.0, 0.0]
        self.phase = 0

    def get_action(self):
        if self.phase == 0:
            action = {"control": "move", "xyz": self.obj_xyz, "gripper": 1.0}
            self.phase = 1
        elif self.phase == 1:
            action = {"control": "gripper", "value": -1.0}
            self.phase = 2
        else:
            action = {"control": "move", "xyz": self.goal_xyz, "gripper": -1.0}
            self.phase = 3
        return action

    def update_step(self, outcome, obs, vision):
        pass
```

(88 env steps, success; trimmed of its comments and type hints.) The 27B started near that level and moves less.

**Cost per step** (g6e, L40S 48 GB; means over 20 steps): 9B, 16 x 8 programs, 117 trained sequences, 427k tokens:
rollout 416 s (generation plus DAPO resampling; the episodes themselves take seconds on 16 CPU workers), update 338 s,
about 12.5 min per step on 2 GPUs (0.42 GPU-hours), plus a 5 min eval every 10 steps. 27B, 8 x 8 programs: rollout
567 s, update 437 s, about 17 min per step on 4 GPUs (1.1 GPU-hours), plus a 17 min eval (200 greedy programs on vLLM
tensor-parallel 2).

### Comparison (ML10, success)

| Policy | Training tasks | Held-out tasks (zero-shot) |
|---|---|---|
| Turn-by-turn Qwen3.5-4B, cloned + RL, object and goal in text (the recipe) | 0.99 | 0.38 |
| PEAR's 27B checkpoint, RL (xhigh reasoning) | 0.42 | 0.49 |
| Metaworld WAM's own policy | 0.86 | 0.15 |
| Qwen3.5-27B programs with the WAM as `policy` control, evolved (held-out zero-shot) | 0.95 | 0.49 |
| `grab_and_carry`, one hand-written 10-line program | 0.70 | 0.61 |
| Qwen3.5-9B code writer: zero-shot / evolved / RL step 80 | 0.12-0.14 / 0.57 / **0.62** | 0.13-0.19 / 0.00 / **0.62** |
| Qwen3.5-27B code writer: zero-shot / evolved / RL step 50 | 0.51-0.52 / 0.71 / 0.56 | 0.50-0.56 / 0.53 / 0.46 |

ML45 (no RL run here):

| Policy | Training tasks | Held-out tasks (zero-shot) |
|---|---|---|
| Turn-by-turn Qwen3.5-4B, cloned + RL (the recipe) | 0.86 | 0.41 |
| Metaworld WAM's own policy | 0.75 | 0.44 |
| `grab_and_carry`, hand-written | 0.54 | 0.50 |
| Qwen3.5-27B code writer: zero-shot / evolved | 0.41 / 0.70 | 0.46 / 0.49 |

**Related:** [ASPIRE on Metaworld](aspire.md) integrates another code-as-policy harness on the same simulator,
frame and positions, with a primitive API and a verified skill library (`pick_up`, `carry_to`, `push_to`, ...) in the
prompt. Its zero-shot Qwen3.5-27B numbers without the library (0.60 / 0.55) match this page's (0.52 / 0.50); with the
library they are 0.90 / 0.79. A library of generic skills does in the prompt what RL found here for the 9B.

### Open problems

- **The interface gives a lot away.** With the object's and the goal's positions, one generic program scores 0.70 /
  0.61. RL on the 9B found that program; nothing yet beats it on held-out tasks. Tasks it cannot do need something
  else: drawer-open (pull a handle away from the goal direction), lever-pull, basketball, peg-insert-side, and the
  hand cannot follow a hinge (door-open by grabbing the handle and moving straight to the goal works only some of the
  time).
- **Greedy evals are one program per task.** A held-out task's score is close to all or nothing and moves by 0.3-0.8
  between evals (27B shelf-place 0.70, 0.35, 0.15, 0.40, 0.70). Several programs per task (sampled), or pooling evals,
  would give tighter numbers.
- **Positions, not perception.** Programs read Metaworld's object position, and the goal, which ML benchmarks hide,
  as our turn-by-turn recipe does. A version that finds objects in the image (`vision.detect` on a perception server)
  is the harness's intended setting and is not tried here.
- **The WAM as a motor skill.** Bound as the `policy` control it takes evolved training-task programs to 0.95, but
  the held-out programs gain nothing (0.49): the WAM itself barely transfers (0.15), and a program written zero-shot
  cannot know when its policy will work. Each call also costs a WAM forward pass and a render (GPU only).
- **RL cost.** Every step sends the full 2.5k-token prompt and up to 4096 generated tokens per program; most of a
  step is generation and the update, not the simulator.
