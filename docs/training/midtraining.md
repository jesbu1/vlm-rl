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

- **The stack costs the recipe clone 0.06** (0.64 on the shipped image's vLLM 0.33): every comparison uses one stack.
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
