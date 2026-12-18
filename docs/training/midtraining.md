# Mid-training the steering VLM

The VLM that steers our low-level policy (Qwen3.5-4B, LoRA on the MLPs; turn-level hand moves in cm + grip, see
[LIBERO](../environments/libero.md)) is cloned from templated demonstrations and then RL-trained. This track asks
which **mid-training** before that, if any, makes it reason and steer best and transfer furthest, starting with
EgoLAP-style motion-level reasoning generated from simulator data, and measuring what it costs in general skills.

## Why simulator data, and its risks

The simulator gives dense, exact and free labels: object poses, contacts, grasps, which goal predicates hold, the
next subgoal, success. The risks: simulator-specific visuals (tested by the visual domain R), templated language,
forgetting general skills (tested by general spatial benchmarks), and leakage of held-out tasks (excluded by rule).
Amazon FAR's Ora-BF16 (Qwen3.5-9B mid-trained on robot data) was worse zero-shot on our protocol than its base, and
its own report shows RoboSpatial down 19 points: mid-training can hurt.

## EgoLAP's motion-level reasoning (Zha et al. 2026)

EgoLAP pairs each language action ("move forward 5 cm, move left 2 cm, close gripper", one second of hand motion)
with a short **motion rationale**: a concrete end-effector-object relation with its contact or support evidence,
what the next motion must achieve physically, and the motion in direction words, without copying the magnitudes.
Their labels come from Gemini given the frames, the true action and the recent action history. Findings that shape
ours:

- motion-level reasoning lifts language actions most (real-world progress 44.5% to 80.1%; simulation zero-shot 16.4%
  to 38.3% with human data);
- an ECoT-style composite (subtask, object boxes, visual trace) in front of the action **hurts** (5.3%), and stacked
  in front of motion reasoning caps it (14.4% vs 38.3%): our perception targets are separate samples, never in the
  command chain;
- GRPO that samples rationales never seen in training did worse than sampling actions only.

## The data

**Tasks and demonstrations** (`vlmrl/midtrain/tasks.py`, enforced on every episode when a corpus is built): the 122
training tasks of the five standard suites, demonstrations 0-44. Never: the held-out tasks (libero_spatial and
libero_object 7-9), any LIBERO-PRO or LIBERO-PLUS suite, demonstrations 45-49 (the probes'), and the two libero_90
tasks whose goal equals a held-out task's in another scene (52 and 53: the milk / the orange juice into the basket).

**Collection** (`scripts/midtrain_collect.py`, against the simulator server with the straight-line controller): the
waypoint expert of every demonstration through the exact text protocol, each turn with the exact scene facts
(`vlmrl/flexpi/facts.py`). Two sources:

| source | what | coverage | observation distribution |
|---|---|---|---|
| `demos` | each turn of the expert's plan along the recorded demonstration (`libero_sim.demo_plan`: its waypoints, at most 15 cm per move) starts from the recorded state there, restored and rendered (no physics); the command is the displacement to where the demonstration is at the turn's end | every demonstration succeeds: all 122 tasks, articulated ones too | the demonstration's hand orientation; "Last move" is the recorded displacement |
| `straight` | the same expert executed by the straight-line controller from the demonstration's initial scene, as behaviour cloning and the evaluations run | fails where a task needs a rotation or a contact (drawers, the stove) | exactly the evaluation's |

Scene facts per turn (never shown to the policy): every goal entity of the BDDL goal (`on` / `in` objects and
targets, the region or fixture of `open` / `close` / `turnon` / `turnoff`) with its position (world, the move frame,
the agentview image) and image box (its geoms' bounding boxes, projected), whether the fingers touch it and both
finger pads hold it, how far it was lifted, each goal predicate's truth, and success. The server's `"all_goals"`
start option also lists the articulated entities in the object lines (only tasks with such goals change; every
evaluation task is pick-and-place).

## The targets

**Motion rationales** (`vlmrl/midtrain/reasoning.py`, the protocol's `reason=motion`): three sentences, then the JSON
move on the last line. The active goal is the one about the held object, else the unsatisfied one the move brings
the hand closest to; its phase (approach, align, descend, grasp, lift, carry, lower, release, retreat; reach, grip,
actuate, let go for drawers and knobs) follows from the gripper, the contacts and the move. For example, carrying:

> The akita black bowl is held between the closed fingers, off the table. The plate is about 17 cm away: below,
> nearer the camera and to the right. It is over the plate and has to come down onto it. Move the hand mostly toward
> the camera, a little down, keeping the gripper closed.
> `{"dx": 0.4, "dy": -6.7, "dz": -2.2, "grip": "close"}`

The system prompt asks for the three sentences before the JSON. Phrasings vary by a seeded choice of two per
sentence.

**Perception targets** (`vlmrl/midtrain/perception.py`), question-answer samples on the protocol's own frames:
goal-entity points and boxes and the gripper's point in Qwen-VL's grounding format (0-1000 coordinates), holding /
touching / predicate yes-no questions, the next subgoal in words, and success.

**General replay** (`scripts/midtrain_replay.py`): first turns of single-image samples from The Cauldron's subsets
not built on COCO images (TextVQA, TextCaps, CLEVR, AI2D, ScienceQA, ChartQA, IconQA), so CV-Bench's COCO images stay
unseen.

## Paradigms

Everything but the mid-training is fixed: the same stage B clone, the same evaluation.

| | stage A (mid-training) | stage B (the clone) |
|---|---|---|
| M0 | none | the 14 RL tasks' straight-line transcripts with motion reasoning: 60 steps of 640 turns at lr 5e-5 (the behaviour-cloning recipe's scale) |
| M1 | the 122 tasks' transcripts with motion reasoning (both sources, successful episodes) | as M0 |
| M2 | M1 + perception samples | as M0 |
| M3 | M2 + general replay | as M0 |
| M0-answer | none | the same transcripts, answer only (today's recipe) |
| M1-answer | the 122 tasks' transcripts, answer only | as M0-answer |

M1-answer separates "more tasks" from "reasoning".

## Evaluation

1. **Zero-shot steering, fixed executor:** the straight-line controller (cheap, deterministic) for every paradigm,
   Flex-π `trust` for the finalists: the main set (training tasks, held out, LIBERO-PRO positions / objects /
   language; 192 episodes) and LIBERO-PLUS (96; `configs/libero/plus_tasks.json`).
2. **Visual domain gap:** the same main set rendered in domain R (`vlmrl/flexpi/domain.py`: camera moved and turned,
   amber light, tinted surfaces; outside LIBERO-PLUS's perturbations). Simulator mid-training that overfits the
   simulator's look loses more here.
3. **As an RL starting point:** a short GRPO run from each of the top two, reasoning on (the LIBERO RL setup, plateau
   rule).
4. **Forgetting:** CV-Bench (2,638 questions) and RoboSpatial-Home (350) for the base model, after stage A and after
   stage B (`scripts/midtrain_forgetting.py`).

## Running it

```bash
# collection (the simulator server in Flex-π's environment, straight-line controller, no Flex-π model)
python -m vlmrl.flexpi.server $FP --libero-root <LIBERO-PRO> --hdf5-dir <hdf5> --method straight --workers 8 --port 8795
python scripts/midtrain_collect.py --url http://localhost:8795 --source demos --out <data>/demos
python scripts/midtrain_collect.py --url http://localhost:8795 --source straight --out <data>/straight

# stage A (M1) and stage B, dataset SFT without a simulator (configs/experiment/libero_midtrain.yaml)
python scripts/train.py experiment=libero_midtrain "sft.episodes=[<data>/demos,<data>/straight]" out_dir=runs/mid_a1
python scripts/train.py experiment=libero_midtrain "sft.episodes=[<data>/straight]" \
    "sft.tasks=[libero_spatial:0-6,libero_object:0-6]" sft_steps=60 init_adapter=runs/mid_a1/ckpt_sft out_dir=runs/mid_m1
# M2 / M3: + sft.perception=0.5, + "sft.replay=[<replay>]" sft.replay_frac=0.2; answer only: sft.reason=none

# evaluations: main set, LIBERO-PLUS and the main set in domain R, straight-line executor
REASON=motion scripts/libero_job.sh runs/mid_evals main,plus,main_R m1=runs/mid_m1/ckpt_sft base=base
python scripts/midtrain_forgetting.py eval --bench <bench> --adapters base=base m1=runs/mid_m1/ckpt_sft --out f.json
```

On AWS Batch, `docker/Dockerfile.libero` (built by `docker/build_libero.sh`) adds the Flex-π / LIBERO environment and
a LIBERO-PLUS tree to the training image, so one job runs the server, vLLM and the evaluations. Notes from running
it:

- The image installs its own copy of the repo; a job running another checkout puts it on `PYTHONPATH` (the trainer
  environment's editable install would otherwise win).
- Two 4-GPU jobs can land on one 8-GPU host and share its network: give each job its own ports (`PORT_BASE` in
  `scripts/libero_job.sh`), or the second server or vLLM fails to bind, or worse, talks to the other job's.
- Demonstrations for the server (collection, RL starts) come as slim copies (`scripts/libero_slim_hdf5.py`: states,
  hand positions and actions only, 461 MB for the 122 training tasks instead of 94 GB).

## Molmo3 as a base

Ai2's Molmo3-4B (Qwen3-4B-Instruct-2507 with a SigLIP 2 so400m encoder; strong pointing and spatial perception) is
the second base-model axis, at matched size. It needs transformers >= 5.26 and vLLM's main branch (vLLM 0.35 has no
Molmo3), so it runs in a separate image tag (`docker/Dockerfile.molmo3`), leaving the shared image and lockfiles as
they are. `scripts/check_base_model.py` checks a new base end to end (LoRA targets, the protocol's loss masks, an
update, vLLM adapter hot-loading and the trainer-vs-vLLM log-prob gap); `scripts/probe_pointing.py` scores raw
pointing at the goal objects against the simulator's points.

## Results

All numbers greedy, zero-shot outside the training tasks, the straight-line executor, episodes in brackets.

**Reference: today's answer-only recipe clone** (60 behaviour-cloning steps on the 14 RL tasks, privileged object
lines):

| set | training tasks | held out | PRO positions | PRO objects | PRO language | all |
|---|---|---|---|---|---|---|
| main | 0.84 (56) | 0.54 (24) | 0.41 (56) | 0.71 (28) | 0.71 (28) | 0.64 (192) |
| main in domain R | 0.88 (56) | 0.67 (24) | 0.45 (56) | 0.68 (28) | 0.61 (28) | 0.66 (192) |

LIBERO-PLUS 0.74 (96; background 0.81, camera 0.75, language 0.75, layout 0.69, light 0.88, robot initial state
0.56, 16 each). Domain R costs this clone nothing: with the goal objects' offsets in the text (privileged simulator
state) its moves barely depend on the image, hence the image-only arm (no object lines) for the clones.

**Zero-shot bases** (privileged object lines): Qwen3.5-4B and Molmo3-4B both 0.00 on the main set (192) and
LIBERO-PLUS (96), answer-only and with the motion prompt; Molmo3 with the motion prompt writes no JSON move in 54% of
its replies, the Qwen base toggles the gripper on half its moves. The floor every clone starts from.

**Raw pointing on LIBERO frames** (200 frames of the collected demonstrations, "Point to the {object}", against the
simulator's exact image points; `scripts/probe_pointing.py`):

| base | replies with a point | median error (fraction of the image side) | inside the object's box |
|---|---|---|---|
| Molmo3-4B (its grounding head) | 0.92 | 0.016 | 0.61 |
| Qwen3.5-4B (JSON `point_2d`) | 0.86 | 0.196 | 0.29 |

**Data** (demonstrations 0-44 of the 122 training tasks): the demonstration source has 5,490 episodes (success flag
0.985 at the final recorded state) and 70,130 turns of successful episodes (libero_90 47,159, libero_10 9,566,
libero_goal 4,888, libero_object 4,465, libero_spatial 4,052); the straight-line source on the 14 RL tasks has 630
episodes, 429 successful (0.68), 4,806 turns (stage B's data).

**Molmo3 in practice:** 410 image tokens per 256x256 frame (Qwen3.5-4B: 66), so protocol samples are about 1.2-1.5x
longer. vLLM's Molmo3 needs FlashInfer for its bidirectional image prefix, whose prefill kernels are compiled at
first use (ninja and nvcc, absent from the image; FlashAttention is refused): its evaluations use the trainer's HF
generation (`ROLLOUT=hf`). Its chat template has no system role (`system_in_user`) and never closes the last
assistant turn (it writes `<|im_end|>` only when the next user turn opens), so a trained reply would lack its end
token and the clone would never stop: the policy appends the end-of-turn token to a final reply whenever the template
leaves it open (`HFPolicy.close_reply`). Its native pointing tokens are pointers of a separate grounding head (their
log-probabilities are the head's, and earlier answers must be passed back with their grounding indices), so they
cannot round-trip through the text protocol as is; `reason=locate` uses text coordinates for both bases.

**SFT cost** (one L40S, 480-sample steps): Qwen3.5-4B answer-only 166 s, motion 254-363 s; Molmo3-4B answer-only
252 s, motion 364-379 s. Motion samples carry about 80 reasoning tokens per reply and every earlier reply's reasoning
in the text history.

**Stage B: weighting and stack** (all on the molmo3 stack: transformers 5.27.1, vLLM nightly; privileged object lines;
turn-limit endings in brackets after the main set):

| clone (stage B only, from the base) | main (192) | main in R (192) | LIBERO-PLUS (96) |
|---|---|---|---|
| today's recipe clone (behaviour cloning, 60 steps) | 0.58 (0.23) | | |
| M0-answer, turns weighted equally | 0.49-0.54 (0.28-0.33) | 0.58 | 0.54 |
| M0-answer, episodes weighted equally (`sft.weighting=episode`) | 0.60 (0.20) | 0.56 | 0.68 |
| M0, motion reasoning, turns weighted equally | 0.16 (0.41) | 0.20 | 0.24 |
| Molmo3-answer, turns weighted equally | 0.45 (0.51) | 0.36 | 0.43 |

- **The stack costs the recipe clone 0.06 on main** (0.64 on the shipped image's vLLM 0.33), 0.18 in domain R and
  0.16 on LIBERO-PLUS: every comparison uses one stack (see "The serving stack" below for why).
- **Weight episodes, not turns.** The straight-line expert's successful episodes run 10-30 turns, the long ones full of
  re-issued waypoints after slow moves; sampling turns uniformly over-weights that dithering, and the clone stalls
  (more episodes end at the turn limit). Weighting every episode the same, as behaviour cloning's `traj_mean` does,
  recovers the recipe clone's level; it is stage B's weighting from here on (stage A stays per turn).
- **Templated motion reasoning learned from successes hides failures.** M0's transcripts show the gripper closing
  3 cm beside the bowl, the bowl staying on the table (its object line falls behind the hand), and the reasoning going
  on "the gripper is closed on the akita black bowl, off the table ... carry it over the plate": in every training
  episode closing meant holding, so the rationale follows the grip command, not the evidence. Hence the failed-grasp
  recovery data below.

**Failed-grasp recovery data** (`vlmrl/midtrain/recovery.py`, `sft.recovery`): in failed episodes, a close counts as
missed when two turns later nothing is held and the object has not come up; every later turn (until something is held
again) is relabelled from the facts with a generic recovery move (gripper closed and empty: lift 5 cm and open; open
and empty, not over the object: back to 8 cm above it) and its truthful rationale ("the gripper is closed but empty;
the bowl is ... The gripper has to open again before it can grasp the bowl"). Failed episodes only, so no state gets
two labels: 2,616 such turns on the 14 RL tasks, about 22.5k on the 122 training tasks.

### Round 1: every paradigm, stage A then stage B

Stage A: 100 steps x 480 samples (48k) on the 122 training tasks, demonstrations : straight-line executions 70:30;
stage B: the 14 RL tasks' straight-line clone, 60 x 480, episode-weighted. Everything on the molmo3 stack, greedy, the
straight-line executor, privileged object lines unless "img" (image only). Qwen arms are served by the vLLM nightly,
Molmo3 arms by the trainer's HF generation, so **Qwen-vs-Molmo3 comparisons cross serving paths**. One evaluation of
192 episodes moves by about 0.05 between runs of the same adapter (below), so **differences under about 0.07 on the
main set are not significant**. Turn-limit endings (TL) after each success rate; "hold claims": the share of turns
with nothing held whose reasoning says the gripper holds something (`rationale_faithfulness`).

| arm | main (192) | TL | main in R (192) | TL | LIBERO-PLUS (96) | TL | hold claims |
|---|---|---|---|---|---|---|---|
| recipe clone (reference: behaviour cloning, 60 steps) | 0.58 | 0.23 | 0.48 | 0.25 | 0.58 | 0.18 | |
| M0-answer (stage B only) | 0.60 | 0.20 | 0.56 | 0.23 | 0.68 | 0.20 | |
| **M1a** (stage A answer only, then B) | **0.67** | 0.16 | **0.57** | 0.18 | **0.70** | 0.07 | |
| M2 (stage A motion + perception, then B) | 0.34 | 0.31 | 0.30 | 0.31 | 0.40 | 0.27 | 0.40 |
| M3 (stage A motion + perception + replay, then B) | 0.24 | 0.35 | 0.32 | 0.30 | 0.35 | 0.35 | 0.42 |
| M0-motion (stage B only) | 0.16 | 0.41 | 0.14 | 0.33 | 0.19 | 0.43 | 0.39 |
| Qwen-locate-img (stage B only) | 0.04 | 0.52 | | | 0.05 | 0.51 | |
| Molmo3-answer | 0.28 | 0.69 | 0.26 | 0.71 | 0.32 | 0.66 | |
| Molmo3-motion | 0.16 | 0.35 | 0.16 | 0.38 | 0.20 | 0.35 | 0.47 |
| Molmo3-answer-img | 0.04 | 0.85 | 0.03 | 0.86 | 0.08 | 0.83 | |
| Molmo3-locate-img | 0.00 | 0.96 | 0.02 | 0.88 | 0.01 | 0.92 | |

M1 (stage A motion, then B), M1-img, M0-answer-img and Qwen-locate-img in domain R did not finish inside the round's
GPU budget; they are first in the next round's evaluations.

- **Answer-only mid-training helps; it is the paradigm to build on.** M1a over M0-answer (the same stage B without
  stage A): +0.07 on the main set, from LIBERO-PRO's position swaps (0.54 vs 0.38) and the held-out tasks (0.71 vs
  0.62), and the fewest turn-limit endings; level in domain R and on LIBERO-PLUS. Over the recipe clone: +0.09 to
  +0.12 on every set.
- **Templated motion reasoning in the reply hurts closed-loop steering at this scale**, with any weighting: M0-motion
  0.16 against M0-answer's 0.60. Stage A recovers part of it (M2 0.34, M3 0.24), perception targets more than replay
  on top of them, but every motion arm stays far below answer only.
- **The mechanism: the rationale hides failed grasps.** About 40% of the turns with nothing held carry a rationale that
  claims a hold (the reverse: under 1%). In every successful training episode closing meant holding, so after a missed
  grasp the reasoning follows the grip command ("the gripper is closed on the bowl ... carry it over the plate"), not
  the scene, and the next move follows the reasoning. Faithful rationales for failed grasps (the recovery data above)
  and reasoning only at decision points (below) target exactly this.
- **Image-only clones fail at this data scale**, both bases (0.00-0.05): without the object lines they misjudge
  height, descending a third of the way and closing in the air. Molmo3-locate-img points at the goal object every
  turn, but its points are far from Molmo3's raw pointing (median error 0.29 of the image side, against 0.016),
  inflated by the turns after a missed grasp, where it points at the destination while nothing is held.
- **Molmo3 trails Qwen when it answers directly** (0.28 vs 0.60; it undershoots lateral offsets and closes beside the
  object) **and ties it with motion reasoning** (0.16 vs 0.16): across serving paths, and with episode weighting the
  Molmo3 clone did worse than with turn weighting (0.45), unlike Qwen's.

**Forgetting** (CV-Bench 2,638 questions; RoboSpatial-Home configuration 123, compatibility 105, context 122):

| adapter | CV-Bench | Relation | RoboSpatial configuration | compatibility | context | RoboSpatial mean |
|---|---|---|---|---|---|---|
| base Qwen3.5-4B | 0.82 | 0.82 | 0.71 | 0.34 | 0.36 | 0.47 |
| recipe clone | 0.81 | 0.84 | 0.79 | 0.31 | 0.35 | 0.49 |
| after stage A, motion (a_m1) | 0.82 | 0.89 | 0.84 | 0.47 | 0.10 | 0.47 |
| after stage A, answer only (a_m1a) | 0.79 | 0.87 | 0.76 | 0.27 | 0.34 | 0.45 |
| after stage A, + perception (a_m2) | 0.81 | 0.88 | 0.54 | 0.17 | 0.22 | 0.31 |
| after stage A, + perception + replay (a_m3) | 0.85 | 0.94 | 0.55 | 0.17 | 0.30 | 0.34 |
| M1a | 0.80 | 0.88 | 0.80 | 0.35 | 0.33 | 0.49 |

- No CV-Bench forgetting anywhere; replay even helps. The first scoring said otherwise (a_m3 0.29): replay teaches
  the "Answer: A" format and the motion stage A narrates ("The cabinet is below the flowers."), which the parser missed;
  it now takes both (`scripts/midtrain_forgetting.py`, and `rescore` re-scores saved replies).
- **Perception targets bias yes/no answers to "No."** (RoboSpatial configuration 0.54 vs 0.71, compatibility 0.17 vs
  0.34): their holding / touching / relation / success questions are "No." on most frames. Balance yes and no per
  kind before using them again. a_m1's context score is format drift (it answers placement questions in a counting
  style, cut off before the point).

### The serving stack

The molmo3 stack (transformers 5.27.1, a vLLM nightly) measured 0.06 below the shipped stack for the recipe clone on
the main set, 0.18 in domain R and 0.16 on LIBERO-PLUS; those runs also differed in how often the simulator was
rebuilt mid-episode (never in the shipped run, before every move in the molmo3 runs: see "Env rebuilds" below), so
the gaps are not the stack's alone. A CPU-only comparison of the two stacks on LIBERO-PLUS frames and the evaluation's
prompts:

- **The same:** the image processor (Qwen2VLImageProcessor; a 256x256 frame is exactly its minimum pixel count, so
  no resize: 64 image tokens, pixel values bit-identical under transformers 5.20.2 and 5.27.1), the chat template
  token for token, the sampling defaults (Qwen3.5-4B ships no generation config), and the simulator (the molmo3 image
  is the shipped image plus one layer; commanded vs executed moves agree the same way on both).
- **Different: vLLM's numerics.** The nightly runs FlashInfer's CuTe-DSL kernels for the 24 Gated DeltaNet
  (linear attention) layers' prefill on SM8x GPUs, where vLLM 0.33 ran Triton/FLA; hybrid prefix caching and several
  custom ops changed too. The moves are digits with near-tied tokens, so small logit shifts flip them and the closed
  loop compounds them.
- **Greedy vLLM evaluations are not reproducible run to run:** vLLM is not batch-invariant, and the same adapter on
  the same stack gave different first replies in 4 of 4 matched episodes and 0.54 vs 0.49 on the main set.

Pins for every Qwen evaluation and RL rollout on this stack (VLLM_EXTRA and the environment of
`scripts/libero_job.sh`): `--additional-config '{"gdn_prefill_backend": "triton"}' --no-enable-prefix-caching` and
`VLLM_BATCH_INVARIANT=1` (reproducible greedy decoding).

**The pins, measured** (round 2: the recipe clone on the main set and LIBERO-PLUS, twice with batch invariance and
twice without):

| pinned stack | main (192) | LIBERO-PLUS (96) | episodes that differ between the two runs | wall time (main + PLUS) |
|---|---|---|---|---|
| batch-invariant | 0.53, 0.52 | 0.66, 0.67 | 1 of 192, 1 of 96 | 2426 s, 2420 s |
| not batch-invariant | 0.48, 0.50 | 0.58, 0.62 | at least 32 of 192, at least 38 of 96 | 2432 s, 2377 s |

- **Batch invariance makes greedy evaluations reproducible** (one episode in 192) **at no cost** (0.996x the wall
  time), so every round-2 evaluation and RL rollout runs with it.
- **The pinned, batch-invariant stack measured about 0.1 below the shipped stack's run of the same adapter** (0.53
  vs 0.64 on the main set, 0.52 vs 0.66 in domain R, 0.66 vs 0.74 on LIBERO-PLUS), **but that is not established as a
  stack effect:** the shipped run was a single, non-reproducible draw, and it evaluated on 30 simulator workers, where
  no env is ever rebuilt, while every round-2 evaluation rebuilt the simulator before every move (below).

### Env rebuilds before every move (every round-2 evaluation)

The simulator server (`vlmrl/flexpi/server.py`) keeps at most two tasks' envs per worker and swaps a slot's saved
state into one of them before each move. Its slot assignment spread each task's episodes over the least loaded
workers, so whenever a batch held more tasks than the workers' envs, workers threw envs away and rebuilt them
mid-episode, and **a rebuilt env does not reproduce a restored state** (fixtures placed anew, up to 1.5 cm; the hand
about 0.5 cm off on the next step). Each env build logs one benchmark line, so the server logs count them (a main-set
evaluation makes about 2,800 moves):

| evaluation | workers for 48 tasks | env builds (main set) | rebuilt before |
|---|---|---|---|
| shipped-stack reference (0.64 / 0.66 / 0.74) | 30 | 116 | no move |
| round 1, some arms (24 workers) | 24 | 93-108 | no move |
| round 1, some arms (20 workers) | 20 | 1,200-2,600 | about half the moves |
| round 1, the main table's evaluations (10 workers) | 10 | 2,600-4,800 | every move |
| **round 2, node P (every arm)** | 8 | 2,825-3,730 | **every move** |
| **round 2, RL: in-loop evaluations (14), checkpoints and finals (10)** | 10-14 | | **every move** |
| round 2, RL training rollouts (6 tasks x 8 on 14 workers) | | | about 12% of the moves |

LIBERO-PLUS's halves (48 tasks, one episode each) likewise rebuild before every move on 8-10 workers and never on 30
(a simulation of the assignment, which reproduces the counts above). So **every round-2 number shares one condition,
per-move fixture and hand perturbations, and is comparable with the others, but not with the shipped reference** nor
with round-1 numbers measured on 20 or more workers. Large gaps (answer only vs motion reasoning, image-only) cannot
come from it; a gap of about 0.05-0.1 between the top arms could move if arms differ in how well they correct for
it. The fix (a task's slots stay on one worker; a warning whenever a live slot's env is evicted) is in the server.

**Without rebuilds** (the fixed server, 24 workers x 2 envs for the 48 tasks: no env of a live episode evicted in any
evaluation; the same pinned, batch-invariant vLLM, greedy):

| policy | main (192), rebuilt every move | main (192), clean | hold claims, rebuilt / clean | LIBERO-PLUS (96), rebuilt / clean | hold claims (PLUS), rebuilt / clean |
|---|---|---|---|---|---|
| recipe clone (shipped stack, no rebuilds: 0.64; PLUS 0.74) | 0.53 | **0.69** | | 0.66 / not run | |
| M0-answer | 0.55 | 0.61 | | 0.57 / not run | |
| M1a | 0.61 | 0.75 | | 0.73 / 0.85 | |
| M1a-when-needed | 0.67 | **0.80** | 0.14 / **0.07** | 0.77 / **0.92** | 0.13 / 0.04 |
| M1a, RL step 100 | 0.83 | **0.86** | | 0.85 / 0.93 | |
| M0-answer, RL step 90 | 0.69 | 0.79 | | 0.77 / not run | |
| M1a-when-needed, RL step 80 | 0.73 | **0.86** | 0.30 / 0.20 | 0.81 / **0.96** | 0.37 / 0.16 |

| main set, clean | training tasks | held out | PRO positions | PRO objects | PRO language |
|---|---|---|---|---|---|
| recipe clone | 0.84 (56) | 0.67 (24) | 0.55 (56) | 0.79 (28) | 0.61 (28) |
| M0-answer | 0.77 | 0.58 | 0.38 | 0.79 | 0.64 |
| M1a | 0.84 | 0.79 | 0.61 | 0.75 | 0.82 |
| M1a-when-needed | 0.91 | 0.71 | 0.70 | 0.82 | 0.82 |
| M1a, RL step 100 | 0.93 | 0.75 | 0.80 | 0.93 | 0.86 |
| M0-answer, RL step 90 | 0.89 | 0.83 | 0.64 | 0.82 | 0.79 |
| M1a-when-needed, RL step 80 | 0.95 | 0.92 | 0.73 | 0.89 | 0.89 |

- **No stack gap remains:** without rebuilds the pinned, batch-invariant stack scores the recipe clone 0.69 on the
  main set, against the shipped stack's 0.64 (within noise). The rebuilds cost the clones 0.06-0.16 and the RL
  policies 0.03-0.13 (RL trained with about 12% of its moves rebuilt).
- **The ordering survives, with two changes:** M1a-when-needed 0.80 > M1a 0.75 > the recipe clone 0.69 > M0-answer
  0.61 (stage B alone now falls below the recipe clone); after RL, M1a (100 steps) and M1a-when-needed (80 steps) tie
  on the main set (0.86), M1a-when-needed ahead on LIBERO-PLUS (0.96 vs 0.93), M0-answer's RL at 0.79.
- **Much of the failure-hiding rationale was the rebuilds':** clean, M1a-when-needed claims a hold with nothing held
  on 0.07 of the empty turns (0.04 on LIBERO-PLUS), so it passes the RL gate (< 0.10). RL still doubles and more the
  claims (0.20 / 0.16 at step 80) while it reasons more often.
- Domain R was not re-evaluated without rebuilds, nor the motion and image-only arms (their gaps to answer only, 0.3
  and more, are far beyond the rebuilds' effect).

### Round 2: one deterministic stack, and M1a-when-needed

Every Qwen arm re-evaluated on the pinned, batch-invariant stack (vLLM serving, greedy, straight-line executor,
privileged object lines unless "img"), plus a new reasoning arm, **M1a-when-needed**: stage B from M1a's stage A with
`reason=when_needed` (the facts' rationale, recovery relabels included at 0.15, only at the episode's decision
points: its start, a grip change, a move that made no progress; a bare move otherwise), 60 x 480, episode-weighted
(micro-batch 4 after a CUDA out-of-memory at 8; 333 s per step on one GPU). Differences under about 0.07 on 192
episodes are still sampling noise across start states, though no longer run-to-run noise. Every number in this
section was measured with the simulator rebuilt before every move (above).

| arm | main (192) | TL | main in R (192) | TL | LIBERO-PLUS (96) | TL | hold claims |
|---|---|---|---|---|---|---|---|
| recipe clone (reference) | 0.53 | 0.21 | 0.52 | 0.24 | 0.66 | 0.16 | |
| M0-answer (stage B only) | 0.55 | 0.22 | 0.58 | 0.16 | 0.57 | 0.22 | |
| M1a (stage A answer only, then B) | 0.61 | 0.15 | 0.58 | 0.19 | 0.73 | 0.09 | |
| **M1a-when-needed** | **0.67** | 0.11 | **0.71** | 0.11 | **0.77** | 0.07 | 0.14 |
| M1 (stage A motion, then B) | 0.22 | 0.36 | | | 0.33 | 0.34 | 0.43 |
| M2 (stage A motion + perception, then B) | 0.34 | 0.23 | | | 0.41 | 0.35 | 0.39 |
| M3 (stage A motion + perception + replay, then B) | 0.25 | 0.27 | | | 0.27 | 0.34 | 0.46 |
| M0-motion (stage B only) | 0.21 | 0.31 | | | 0.21 | 0.41 | 0.37 |
| M1-img | 0.07 | 0.55 | 0.04 | 0.53 | 0.08 | 0.58 | 0.48 |
| M0-answer-img | 0.02 | 0.67 | 0.02 | 0.65 | 0.01 | 0.72 | |
| Qwen-locate-img | 0.07 | 0.51 | 0.05 | 0.44 | 0.08 | 0.48 | |

("hold claims": on the main set, the share of turns with nothing held whose reasoning says the gripper holds
something.)

- **M1a-when-needed is the strongest arm on every set:** over M1a +0.06 on the main set (held out 0.71 vs 0.46),
  +0.13 in domain R, +0.04 on LIBERO-PLUS, and the fewest turn-limit endings. It reasons on a third of its turns
  (`reason_frac` 0.33, 252 characters) and its rationales still claim a hold with nothing held on 0.14 of the empty
  turns (0.13 on LIBERO-PLUS, 0.18 in R): a third of the templated motion arms' 0.37-0.46. The reverse error
  (denying a real hold) is 0.02. Without rebuilds it is 0.80 on the main set and 0.92 on LIBERO-PLUS with hold claims
  of 0.07 and 0.04 (above): most of these claims follow grasps the rebuilds made miss.
- **Round 1's ordering holds on the deterministic stack:** answer-only mid-training over stage B alone (M1a 0.61 vs
  M0-answer 0.55 on the main set, 0.73 vs 0.57 on LIBERO-PLUS) over the clone (0.53, 0.66; without rebuilds M1a 0.75
  over the clone 0.69, and M0-answer below it at 0.61); templated motion
  reasoning in every reply far below (0.21-0.34), with 0.37-0.46 hold claims; image-only clones fail (0.02-0.08).
  M2 and M3 reproduce their unpinned main-set numbers (0.34, 0.25 vs 0.34, 0.24); M1, measured for the first time,
  is the weakest of the three.
- **Domain R:** mid-training adds +0.06 over the clone (M1a and M0-answer 0.58 vs 0.52), reasoning when needed +0.19.

**Forgetting, batch 2** (after stage B; base Qwen3.5-4B: CV-Bench 0.82, RoboSpatial configuration 0.71,
compatibility 0.34, context 0.36, mean 0.47):

| adapter | CV-Bench | RoboSpatial configuration | compatibility | context | RoboSpatial mean |
|---|---|---|---|---|---|
| M0-motion | 0.84 | 0.76 | 0.39 | 0.21 | 0.46 |
| M1 | 0.84 | 0.79 | 0.32 | 0.15 | 0.42 |
| M2 | 0.83 | 0.56 | 0.18 | 0.21 | 0.32 |
| M3 | 0.85 | 0.62 | 0.17 | 0.30 | 0.36 |
| M1-img | 0.84 | 0.76 | 0.35 | 0.17 | 0.43 |
| M0-answer-img | 0.84 | 0.76 | 0.26 | 0.32 | 0.45 |

No CV-Bench forgetting after stage B either. The perception targets' yes/no bias survives stage B (M2 and M3:
compatibility 0.17-0.18), and the motion arms lose RoboSpatial context (0.15-0.21 vs 0.36).

**The RL gate** for the reasoning arm, M1a-when-needed's main set >= 0.60 and hold claims < 0.10, passed on success
(0.67) and failed on faithfulness (0.14). It was overridden, M1a-when-needed being the strongest arm on every set,
so that RL could show whether it makes the reasoning more faithful; without rebuilds it passes (0.80, 0.07).

### RL from the mid-trained clones

GRPO from M1a, M0-answer (the control) and M1a-when-needed, the LIBERO RL setup (online in the simulator, the 14
training tasks, lr 2e-6, 6 groups x 8 per step, reward success + 0.25 x goal progress, the straight-line executor),
one pinned, batch-invariant vLLM serving the three runs' LoRAs (one 4-GPU node, a trainer per GPU and one simulator
server, each run in its own worker group). Evaluated, greedy and zero-shot outside the training tasks: the main set
(96 of its 192 episodes) every 10 steps, LIBERO-PLUS and domain R at steps 20 / 40 / 60 / 80, and the full three sets
on each run's last checkpoint; every evaluation with env rebuilds before every move (above). Step times: 488 s
(M1a), 568 s (M0-answer), 639 s (M1a-when-needed: its rationales). The round's budget ended the runs at steps 100,
90 and 80.

| run | main (192) | TL | main in R (192) | TL | LIBERO-PLUS (96) | TL |
|---|---|---|---|---|---|---|
| M1a (clone) | 0.61 | 0.15 | 0.58 | 0.19 | 0.73 | 0.09 |
| **M1a, RL step 100** | **0.83** | 0.06 | **0.77** | 0.05 | **0.85** | 0.06 |
| M0-answer (clone) | 0.55 | 0.22 | 0.58 | 0.16 | 0.57 | 0.22 |
| M0-answer, RL step 90 | 0.69 | 0.06 | 0.73 | 0.03 | 0.77 | 0.09 |
| M1a-when-needed (clone) | 0.67 | 0.11 | 0.71 | 0.11 | 0.77 | 0.07 |
| M1a-when-needed, RL step 80 | 0.73 | 0.02 | 0.76 | 0.03 | 0.81 | 0.05 |

| run (main set by category) | training tasks | held out | PRO positions | PRO objects | PRO language |
|---|---|---|---|---|---|
| M1a: clone, RL | 0.79, **0.96** | 0.46, **0.62** | 0.50, **0.71** | 0.61, **0.89** | 0.64, **0.89** |
| M0-answer: clone, RL | 0.55, 0.82 | 0.46, 0.50 | 0.59, 0.50 | 0.57, 0.86 | 0.54, 0.82 |
| M1a-when-needed: clone, RL | 0.73, 0.89 | 0.71, 0.62 | 0.54, 0.59 | 0.75, 0.71 | 0.71, 0.82 |

The main set (96) in the loop, and the checkpoints' domain R / LIBERO-PLUS:

| step | 0 | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M1a | 0.70 | 0.72 | 0.73 | 0.74 | 0.76 | 0.80 | 0.79 | 0.80 | 0.81 | 0.86 | 0.78 |
| M0-answer | 0.64 | 0.62 | 0.60 | 0.68 | 0.73 | 0.65 | 0.69 | 0.72 | 0.66 | 0.68 | |
| M1a-when-needed | 0.72 | 0.62 | 0.71 | 0.78 | 0.83 | 0.71 | 0.74 | 0.81 | 0.79 | | |
| M1a, R / PLUS | | | 0.71 / 0.74 | | 0.73 / 0.80 | | 0.81 / 0.77 | | 0.83 / 0.86 | | 0.77 / 0.85 |
| M0-answer, R / PLUS | | | 0.62 / 0.65 | | 0.70 / 0.77 | | 0.69 / 0.68 | | 0.70 / 0.78 | 0.73 / 0.77 | |
| M1a-when-needed, R / PLUS | | | 0.71 / 0.82 | | 0.82 / 0.88 | | 0.75 / 0.86 | | 0.76 / 0.81 | | |

M1a-when-needed's reasoning, greedy on the main set (96) in the loop:

| step | 0 | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 |
|---|---|---|---|---|---|---|---|---|---|
| hold claims | 0.12 | 0.13 | 0.14 | 0.21 | 0.19 | 0.17 | 0.31 | 0.33 | 0.30 |
| reason_frac | 0.32 | 0.26 | 0.29 | 0.36 | 0.35 | 0.34 | 0.35 | 0.39 | 0.43 |

All the numbers above were measured with rebuilds before every move; without them (the side-by-side table under
"Env rebuilds"), on the main set (192):

| run | clone, clean | RL, clean | gain |
|---|---|---|---|
| M1a (100 steps) | 0.75 | **0.86** | +0.11 |
| M0-answer (90 steps) | 0.61 | 0.79 | +0.18 |
| M1a-when-needed (80 steps) | **0.80** | **0.86** | +0.06 |

- **RL lifts every mid-trained clone; the two stage-A arms end level and ahead of stage B alone:** without rebuilds
  M1a (100 steps) and M1a-when-needed (80 steps) reach 0.86 on the main set (LIBERO-PLUS 0.93 and 0.96), M0-answer
  (90 steps) 0.79. With rebuilds, M1a's RL looked clearly ahead (0.83 vs 0.73): the reasoning arm lost more to them.
  M1a's RL gains in every category (with rebuilds: held out +0.16, PRO positions +0.21).
- **M0-answer's RL gains most from the lowest start** (+0.18 clean; with rebuilds +0.27 on the training tasks and
  +0.20 on LIBERO-PLUS, but not on the held-out tasks or position swaps, 0.50 / 0.50; clean its held out reaches 0.83
  of 24 episodes).
- **RL makes the reasoning less faithful, not more:** M1a-when-needed's greedy hold claims rise from 0.12 to 0.30
  with rebuilds (0.28 in R, 0.37 on LIBERO-PLUS at the last checkpoint) and from 0.07 to 0.20 (0.04 to 0.16 on
  LIBERO-PLUS) without, while it reasons more often (`reason_frac` 0.32 to 0.43-0.47 with rebuilds, 0.31 to 0.39
  clean; `reason_chars` flat at about 254). In the rollouts (temperature 1), the quantity RL optimizes, hold claims
  fell from about 0.2 to about 0.11 in the first 20 steps and returned to 0.14-0.19; the reward never checks the
  rationale, so a wrong but harmless claim costs nothing. (Its held-out drop with rebuilds, 0.71 to 0.62, is not
  there without them: 0.71 to 0.92, of 24 episodes.)
- **None of the runs has plateaued** (the last three evaluations' mean over the one 60 steps earlier: +0.07, +0.05,
  +0.10); the plateau rule applies from step 120.
- Two runs hit a reward bug once each (an invalid first reply ends an episode before the simulator reports its goal
  progress; fixed in `vlmrl/rewards.py`) and resumed from their last resume state.

Compute: node P (the pinned check, the re-evaluations, forgetting batch 2 and M1a-when-needed's stage B) 24.1 GPU-h,
the RL node 68.4 GPU-h, the clean re-evaluation 2.9 GPU-h: 95.5 GPU-h for the round (round 1: 181.1).

### Next

- RL longer from both stage-A arms (none plateaued by step 80-100), every evaluation on the fixed server.
- A reward term for the rationale's faithfulness (the simulator knows whether the gripper holds anything), since
  success alone lets RL grow the hold claims.
- Domain R, the motion arms and forgetting re-measured without rebuilds where a conclusion depends on them.
