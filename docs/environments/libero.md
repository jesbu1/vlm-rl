# LIBERO through Flex-π

[Flex-π](https://github.com/geyan21/flex-pi) is a 6B world-action model (WAM): a Mixture-of-Transformers that jointly
denoises future RGB (Wan-2.2 VAE latents), 3D pointmaps, DINOv3 features and a 32-step action chunk.
Its LIBERO checkpoint ([`flex-pi/flexpi-libero`](https://huggingface.co/flex-pi/flexpi-libero)) works as a policy on
all four LIBERO suites. Here it is used in three ways:

1. **As a steerable low-level controller.** The VLM sends turn-level hand moves (xyz and the gripper). Flex-π fills
   in the rest of each action chunk (orientation, the exact path) while the chunk is steered onto the move
   (`vlmrl/flexpi/steer.py`, `vlmrl/flexpi/libero_sim.py`). **This works**, best with a trust region: moves end within
   3 cm of the command and keep Flex-π's skill, so the same commands succeed more often than with a straight-line
   controller, and far more often than Flex-π alone when LIBERO-PRO moves the objects.
2. **Online VLM-RL in the simulator with Flex-π as the controller** (Qwen3.5-4B, GRPO from a behaviour-cloned clone).
   **RL improves on the clone** (0.64 → 0.78 on the main set, 0.75 → 0.95 on LIBERO-PLUS), and the VLM-plus-Flex-π
   policy beats Flex-π alone where the objects move (0.59 vs 0.07 under LIBERO-PRO's position swaps); it is level on
   LIBERO-PLUS (0.95 vs 0.94) and behind in distribution (0.82 vs 1.00).
3. **As a world model for offline VLM-RL.** The released checkpoint cannot be one: its visual streams never attend to
   the action stream, so what it imagines does not depend on the actions it is given (see *Imagination* below). **A
   LoRA fine-tune did not make it action-conditioned at the budget tried** (about 11,700 samples, with counterfactual
   branches: imagined frames for different chunks still differ by 1.1 mean absolute pixels where the real outcomes
   differ by 12.3), so the one-step offline RL it was for (below; start states, rewards and server ready) was not run.
   The reward probe on real outcomes shows what it would need: similarity to the same demonstration's reference state
   ranks single moves right 92% of the time. **Command-conditioned imagination did not get there either** (*Flex-π
   as the world model of its own steered execution*, below): with a high-noise training schedule the command moves
   the imagined future on training states (0.62–0.68 of imagined hands nearer their own command's outcome), but not
   on held-out ones.

Results in brief (details below; all in the real LIBERO simulator, MuJoCo 3.3.2):

| | |
|---|---|
| Reproduction (action-only, Flex-π's own eval) | libero_spatial task 0: 5/5; libero_10 task 0: 5/5. Our runtime: libero_spatial task 0: 5/5 |
| Reaching commanded targets (4 suites) | hard-steered chunks (`project`): median hand error 0.7 cm, 94% within 2 cm, cosine 1.00 between commanded and achieved displacement; a straight-line controller: 0.6 cm, 93%; trust-region steering (`trust`): within its 3 cm ball (median 2.8 cm); Flex-π alone: 25 cm |
| Task success from the same commands | `trust` ≈ Flex-π's own policy in distribution (demonstration waypoints 0.95 vs 1.00; straight line 0.80) and the best under LIBERO-PRO's position swaps (0.70 / 0.80 vs straight 0.50 / 0.40 and Flex-π alone 0.10 / 0.00); hard projection (`project`) is no better than the straight line |
| Imagination with given / steered / guided actions | identical frames for any given chunk (max pixel difference 0); guided futures no closer to their own move's ground truth than to the other move's (22.35 vs 22.36 dB) |
| World model (LoRA fine-tune for action conditioning) | no-go: imagined frames for different chunks differ by 1.1 mean abs pixels (real outcomes: 12.3), no closer to their own outcome (PSNR 19.62 vs 19.68 dB) |
| World model of its own steered execution (command-conditioned imagination, ~240 GPU-hours) | no-go: the action expert reads the future weakly (0.63 own-closer on real futures); with a high-noise schedule the command moves the imagined hand on training states (0.62–0.68, bar 0.8), not on held-out ones (loss gap ≤ 0.5%); the 5,000-step model's imagination is at chance in the simulator (hand 0.44–0.58; contact objects 0.00–0.58) |
| NVIDIA Cosmos3-Edge as the world model (zero-shot; *Cosmos3-Edge* below) | no-go: through its DROID Franka domain with a fitted action frame, the imagined wrist view is closer to its own move's outcome in 0.74–0.75 of pairs, the agentview, sideview, tracked hand and tracked object in 0.51–0.61, contact moves no better (648 branches, training / held-out / LIBERO-PRO) |
| One-move rewards on real outcomes (1,320 move pairs) | similarity to the demonstration's reference state 0.92 (per patch), depth 0.84, `action_align` 0.67, the demonstration's final frame 0.58, VLM judges 0.50 |
| Online VLM-RL (90 GRPO steps from the clone) | main set (training tasks, held out, LIBERO-PRO): clone 0.64 → RL 0.78 (Flex-π alone 0.71); LIBERO-PRO position swaps 0.41 → 0.59 (Flex-π 0.07); LIBERO-PLUS: 0.75 → 0.95 (Flex-π 0.94) |

The aggregated numbers are in `reports/data/flexpi_libero.json`. Success rates are over 10–20 episodes per cell
(about ±0.1–0.15 standard error).

## Setup

Flex-π runs in its own environment: Python 3.10, torch 2.7.1+cu128, LIBERO and robosuite 1.4 with **MuJoCo 3.3.2**
(the version that rendered the dataset). Follow Flex-π's `docs/INSTALL.md` (the uv recipe; FFmpeg 6 from the system
works for this use). This repo needs no extra packages for it: put the repo on `PYTHONPATH` in that environment.

```bash
git clone --recurse-submodules https://github.com/geyan21/flex-pi && cd flex-pi
uv venv --python 3.10 .venv && source .venv/bin/activate
UV_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu128 uv pip install --index-strategy unsafe-best-match -e ".[libero,serve]"
uv pip install --reinstall --no-deps --index-url https://pypi.org/simple torchcodec==0.5
uv pip install --no-deps robosuite==1.4.0
export DIFFSYNTH_MODEL_BASE_PATH=<dir for the Wan VAE / umT5 weights>     # fetched once, ~13 GB (INSTALL.md 2.1)
hf download flex-pi/flexpi-libero --local-dir <ckpt dir>                        # 12 GB
hf download flex-pi/libero_mujoco3.3.2_depth --repo-type dataset --local-dir <data dir>   # 12 GB
hf download yifengzhu-hf/LIBERO-datasets --repo-type dataset --include "libero_spatial/*" --local-dir <hdf5 dir>  # demos' simulator states
```

Out-of-distribution suites: [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO) (clone it and copy its Hugging Face
`bddl_files` / `init_files` into `libero/libero/`) and [LIBERO-PLUS](https://github.com/sylvestf/LIBERO-plus) (clone it
and unzip its `assets.zip` from `Sylvest/LIBERO-plus` into `libero/libero/`, ~10 GB). Each is a whole LIBERO tree:
pass it as `--libero-root`; one server serves one tree. LIBERO-PLUS's env wrapper imports ImageMagick's `wand` and
scikit-image for its Sensor Noise tasks only; without them, guard those imports and leave that category out.

`vlmrl.flexpi.runtime.FlexPi` builds the model exactly as Flex-π's LIBERO eval does (the run's saved config, its
dataset statistics, the 448x512 T-shape composite of the wrist and agentview cameras plus their depth). It builds the
model on the CPU and keeps the umT5-XXL text encoder there (prompts are encoded once and cached), so one instance
needs about 14 GB of GPU memory.

## Steering: the VLM's moves, executed by Flex-π

A move is a hand target (or displacement) and optionally the gripper. Every chunk is sampled by flow matching from
noise in 4 steps; at each step the clean estimate `x0 = x - s v` is edited before the step is taken:

| method | what it does |
|---|---|
| `project` | inpainting: the xyz channels of the first `n` actions are shifted (least squares, uniform within each segment of 8 steps) so the move is covered at a constant pace, segment by segment; the gripper channel is set; rotations and the path within a segment stay Flex-π's |
| `trust` | `project` onto a ball of 3 cm around the command: where Flex-π's own chunk already ends within it, its endpoint is kept (a move ends within 3 cm) |
| `sdedit_project` | starts from a straight-line chunk noised to half the schedule, then as `project` |
| `guide` | gradient steps on the noisy chunk (through the action expert, Polyak step sizes) that lower the per-segment displacement error; no hard constraint |
| `sdedit` | the straight-line chunk noised to half the schedule and denoised by Flex-π, no constraint (projection onto its own policy) |
| `straight` | no Flex-π: LIBERO's OSC controller driven straight at the target every step, no rotation |
| `policy` | Flex-π's own chunks (the target is ignored): what it would do anyway |

Displacements use a linear model of LIBERO's OSC controller fitted on the demonstrations (about 1.03 cm of hand motion
per step per unit of xyz action; median error 1.7 cm over 8 steps), so execution re-steers every 8 steps on the
remaining displacement until the hand is within 1 cm (at most 64 steps), then holds there while the gripper closes or
opens (10 steps). Constraining only the chunk's total displacement was not enough: execution runs only the first
segment before re-steering, and Flex-π's own motion dominated that prefix (the hand drifted toward its own goal,
moving opposite to the command in some cases), hence the per-segment pace.

### Reaching

From LIBERO start states after 0–60 steps of Flex-π's own policy (so some moves start mid-task), commands to random
targets 5–15 cm away and to 8 cm above the scene's objects, each executed with every method from the same simulator
state (`scripts/flexpi_steer_eval.py reach`):

| method | commands | hand error, median (cm) | p90 (cm) | within tolerance | cos(commanded, achieved) | steps per move | s per move |
|---|---|---|---|---|---|---|---|
| `straight` | 80 | 0.6 | 1.0 | 0.93 | 1.00 | 26 | 0.7 |
| `project` | 80 | 0.7 | 0.9 | 0.94 | 1.00 | 30 | 3.8 |
| `trust` (3 cm ball) | 32 | 2.8 | 2.9 | 0.97 | 0.98 | 32 | 3.6 |
| `sdedit_project` | 48 | 0.7 | 1.4 | 0.90 | 1.00 | 32 | 2.5 |
| `guide` | 48 | 0.7 | 1.2 | 0.96 | 1.00 | 39 | 17.4 |
| `sdedit` (libero_spatial only) | 24 | 18.0 | 36.9 | 0.00 | 0.02 | 64 | 4.8 |
| `policy` | 48 | 24.8 | 41.4 | 0.00 | 0.12 | 64 | 5.4 |

Tolerance: 2 cm, 3 cm for `trust` (its moves end once inside the ball). Commands on the four suites (two runs: libero_spatial tasks 0–2 with 3 start states each and libero_goal,
libero_object, libero_10 tasks 0–1 with one, every method; then all four suites' tasks 0–1 with one start state for
`straight`, `project` and `trust`), half to random targets and half to 8 cm above an object. In the first run the
misses are five targets the hand cannot reach directly (out of reach, or behind something): the straight line and both
hard projections miss all five (ending 2–6 cm short), `guide` reaches three of them. The hard-constrained methods
follow the command as accurately as the straight-line controller and take a few more steps (Flex-π's paths are not
straight); `trust` ends inside its ball, where Flex-π's own chunk pulls it (still in the commanded direction, cosine
0.98); `guide` is as accurate as `project` but five times slower; `sdedit` (projection onto Flex-π's own policy) ignores the command, as
Flex-π alone does. Wall-clock includes the simulator (about 28 ms per step with two 256x256 cameras and depth) and
was measured with other jobs on the GPU.

### Task success from simple command sources

The same commands drive every method; Flex-π alone (`policy`) is the reference.

* **Demonstration waypoints** (`waypoints`): a LIBERO demonstration's hand path, simplified to a few (xyz, grip) moves
  (Ramer–Douglas–Peucker at 2 cm within each gripper segment, about 10–13 moves), from that demonstration's own
  initial state; `replay` executes the demonstration's actions open loop.
* **Retargeted demonstrations** (`scripted --source demo`): a demonstration's moves of the same task shifted to where
  the goal's object and target are now (moves before the grasp follow the object, moves while holding it follow the
  target; objects from the task's BDDL goal), on the benchmark's start states. In distribution: the standard suites.
  Out of distribution: [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO)'s perturbed suites (`_swap`: object
  positions; `_object`: object appearance; `_lan`: paraphrased instructions).

**Demonstration waypoints, from the demonstration's own initial state** (success rate; episodes in brackets):

| suite | `replay` | `straight` | `project` | `trust` | `sdedit_project` | `sdedit` | `policy` |
|---|---|---|---|---|---|---|---|
| libero_spatial (10 tasks × 2 demos) | 0.85 (20) | 0.80 (20) | 0.60 (20) | **0.95** (20) | 0.70 (20) | 0.80 (20) | 1.00 (20) |
| libero_goal (10 tasks × 2 demos) | 0.90 (20) | 0.45 (20) | 0.50 (20) | 0.55 (20) | 0.55 (20) | 0.70 (20) | 1.00 (20) |

**Retargeted demonstrations, benchmark start states** (tasks 0–4 × 2 start states):

| suite | perturbation | `straight` | `project` | `trust` | `sdedit_project` | `sdedit` | `policy` |
|---|---|---|---|---|---|---|---|
| libero_spatial | none | 0.60 | 0.70 | **1.00** | 0.70 | 0.70 | 1.00 |
| libero_object | none | 0.70 | 0.40 | 0.70 | 0.40 | 0.60 | 1.00 |
| libero_spatial_swap | object positions | 0.50 | 0.40 | **0.70** | 0.40 | – | 0.10 |
| libero_object_swap | object positions | 0.40 | 0.40 | **0.80** | 0.40 | – | 0.00 |
| libero_spatial_object | object appearance | 0.80 | 0.50 | 0.70 | 0.70 | – | 1.00 |
| libero_spatial_lan | paraphrased instruction | 0.80 | 0.70 | 0.90 | 0.70 | – | 1.00 |

10 episodes per cell (about ±0.15 standard error). `trust` is `project` onto a 3 cm ball around each command (where
Flex-π's own chunk already ends within 3 cm of the command, its endpoint is kept).

What this shows:

* **Hard steering keeps the command's intent but adds no skill over a straight line.** With the same moves, `project`
  and `sdedit_project` succeed about as often as LIBERO's controller driven straight at the targets, sometimes less:
  Flex-π's orientations along a path it would not have taken do not help.
* **A trust region recovers Flex-π's skill without giving up the command.** `trust` ends every move within 3 cm of
  the command (reaching, above) but lets Flex-π choose where inside that ball, for example where exactly to grasp. On the
  same commands it matches Flex-π's own policy in distribution and beats both alternatives when the objects move:
  0.95 on the demonstration waypoints (straight line 0.80, Flex-π 1.00), 1.00 on retargeted libero_spatial
  (straight 0.60, Flex-π 1.00), and 0.70 / 0.80 on LIBERO-PRO's position swaps, where the straight line gets 0.50 /
  0.40 and Flex-π alone 0.10 / 0.00.
* **Flex-π alone is near perfect in distribution and collapses when the objects move** (0.10 and 0.00 on LIBERO-PRO's
  position swaps; unaffected by its appearance and language perturbations here): it replays memorized motions.
* `sdedit` (no constraint) does what Flex-π would do anyway: the reaching test shows it ignores the command, the same
  trade-off as projecting commands onto the Metaworld WAM's policy.
* Tasks that need a specific rotation or contact (libero_goal's drawers and stove) fail with every command-following
  method: the demonstration's positions alone do not say how to pull a handle.

## Imagination: does Flex-π imagine given moves?

For RL through a world model, the model must imagine the future of *our* moves. In Flex-π's attention mask
(`FlexPi._base_build_mot_attention_mask_unified` and `_apply_joint_flag_deltas` in its `flexpi.py`) the action tokens
attend to the visual streams, but no visual token attends to the action stream, in every regime the checkpoint can
run. The visual futures are therefore a function of the observation, the instruction and the noise only. The
checkpoint was trained with `video_dit_config.action_conditioned: false` (the code has an action-conditioned video
path, but this checkpoint has no weights for it).

`scripts/flexpi_imagine_probe.py` measures it. From LIBERO start states (after 0–60 policy steps), two different
moves A and B (6–12 cm, at least ~120° apart) are executed in the simulator as one 32-step steered chunk each (the
ground truth). Flex-π then imagines the same 32 steps (9 frames) with the same noise in four modes:

| imagination | agentview PSNR vs own move (dB) | vs the other move | wrist, own | wrist, other | hand readout closer to own move | s per 32-step chunk |
|---|---|---|---|---|---|---|
| (real futures, for reference) | – | 21.99 (A vs B) | – | – | 0.88 | – |
| `free`: its own joint generation | 22.53 | 22.04 | 14.94 | 14.50 | – | 1.3 |
| `given`: action stream held clean at the executed chunk | 22.29 | 22.29 | 14.72 | 14.72 | 0.50 | 1.3 |
| `steer`: action stream projected onto the move | 22.29 | 22.29 | 14.72 | 14.72 | 0.50 | 1.3 |
| `guide`: also 4 gradient steps per denoising step on the visual latents | 22.35 | 22.36 | 14.74 | 14.73 | 0.50 | 11.4 |

12 start states (libero_spatial, libero_goal, libero_object; tasks 0–1; 2 states each), 2 moves each, 9 imagined
frames at stride 4. With the same noise, the frames imagined for the two given chunks are bit-identical (max pixel
difference 0 in all 12 states) and identical to `steer`'s: the action stream has no path to the visual streams.
Guidance changes them by hundredths of a dB and not toward the move: the action expert reads the imagined future, but
its gradient does not move the future semantically. The hand readout (a ResNet-18 trained on dataset composites,
2.4 cm median error on held-out dataset frames; `train-readout`, `readout-eval`) places the hand of the real final
frame nearer its own move's end than the other move's in 88% of cases, and the imagined one in 50% (chance).

![Imagination probe](../assets/flexpi/imagination_probe.jpg)

*Agentview frames 0, 8, 16, 24 and 32 steps ahead. Rows 1–2: what moves A and B really do. Rows 3–6: what Flex-π
imagines on its own, with its action stream held at move A's chunk, and guided toward moves A and B: the same
future (its own plan) every time.*

**Conclusion: no-go for offline VLM-RL through this checkpoint.** The frames are sharp (about 22 dB PSNR on the
agentview against the real future), but they show what Flex-π itself would do, whatever the moves. A reward computed
on them would only reward agreeing with Flex-π's own plan. Two ways on, both below: online VLM-RL in the real
simulator with Flex-π as the steered controller, and a LoRA fine-tune that makes Flex-π an action-conditioned world
model for offline VLM-RL.

## Online VLM-RL in the simulator, Flex-π as the controller

`configs/experiment/libero_flexpi.yaml`: Qwen3.5-4B (LoRA on the MLPs) acts through `env=libero`; every move is
executed by Flex-π's `trust` steering in the real simulator (`vlmrl.flexpi.server`).

| | |
|---|---|
| tasks | training: libero_spatial 0–6 and libero_object 0–6 (starts: their demonstrations' initial scenes); held out (zero-shot): libero_spatial 7–9, libero_object 7–9; LIBERO-PRO perturbations of the training tasks: positions swapped (libero_spatial_swap / libero_object_swap 0–6), object appearance (libero_spatial_object 0–6), paraphrased instructions (libero_spatial_lan 0–6) |
| observation | the agentview image (current turn only; the text of earlier turns stays), the gripper's state, the last move, and where the task's goal objects are relative to the hand (LIBERO's object-state observation for the objects of the BDDL goal, in the move frame) |
| action | `{"dx", "dy", "dz", "grip"}` in cm (at most 15), executed by `trust` steering |
| behaviour cloning | 60 steps × 64 episodes of the demonstrations' waypoints through the text protocol, executed with the straight-line controller (no Flex-π calls; success-only episodes kept), lr 5e-5 |
| RL | GRPO from the clone, 6 groups × 8 episodes per step, lr 2e-6, `loss_agg=traj_mean`, temperature 1.0, at most 24 turns |
| reward | `success + 0.25 * goal_progress`: success, plus a quarter of how much of the goal objects' initial distance to their targets was closed (mean over the BDDL goal's pick-and-place predicates; generic) |
| evaluation | greedy, every 10 steps, 2 benchmark start states per task over all 48 tasks above (one eval set: `scripts/libero_eval_summary.py` splits it by category and applies the plateau rule) |

The server runs 30 simulator processes (MuJoCo's physics, ~23 ms per control step, is the CPU cost; rendering a
frame costs ~2 ms) and Flex-π in its own process. A slot is a saved simulator state, swapped into one of a worker's at
most two LIBERO envs before each advance, so any number of episodes fits in a fixed number of envs (each costs ~0.5
GB of GPU memory for its renderer; the workers render on both GPUs). Workers send Flex-π's chunk requests as they
arise; the main loop batches them (up to 16, waiting up to 0.3 s for a fuller batch: one chunk costs 0.35 s alone and
0.13 s in a batch of 16) while the other workers keep stepping. A reset ends the other sessions of its client group, so
the trainer gets one eval set (the default; a balanced sampler covers all its tasks). A worker holds at most two tasks'
envs, so one rollout should span at most twice as many tasks as there are workers (LIBERO-PLUS's 96 tasks are
evaluated in two halves).

**Results** (`runs` of puget, not in the repo; greedy, the same start states for every policy: 192 episodes over the 48
tasks of the main set, 4 per task, and 96 LIBERO-PLUS tasks, one episode each):

| policy | training tasks | held out | PRO positions | PRO objects | PRO language | main set | LIBERO-PLUS |
|---|---|---|---|---|---|---|---|
| clone (behaviour cloning) | 0.68 | 0.79 | 0.41 | 0.75 | 0.75 | 0.64 | 0.75 |
| online RL, step 90 | 0.82 | 0.75 | **0.59** | 0.89 | **0.96** | **0.78** | **0.95** |
| Flex-π's own policy (no VLM) | **1.00** | **1.00** | 0.07 | **0.96** | 0.93 | 0.71 | 0.94 |

| LIBERO-PLUS (16 each) | background | camera | language | layout | light | robot initial state |
|---|---|---|---|---|---|---|
| clone | 0.94 | 0.56 | 0.69 | 0.75 | 1.00 | 0.56 |
| online RL, step 90 | 1.00 | 1.00 | 0.94 | 0.94 | 1.00 | **0.81** |
| Flex-π's own policy | 1.00 | 1.00 | 0.94 | 1.00 | 0.94 | 0.75 |

Episodes per cell: 56 training tasks, 24 held out, 56 positions, 28 objects, 28 language (standard error about ±0.06 on
56, ±0.09 on 24–28, ±0.12 on 16). "Held out" is held out for the VLM only: Flex-π was trained on every LIBERO task.
LIBERO-PLUS: perturbations of the 14 training tasks (`scripts/libero_plus_tasks.py`: 8 per suite and category, spread
over the base tasks and difficulty levels); its Sensor Noise category needs ImageMagick and was left out. All three
policies on the same start states, on the server with every fix below.

* **RL improves on the clone everywhere but the 24 held-out episodes** (0.75 vs 0.79, within noise): +0.14 on the
  training tasks, +0.18 / +0.14 / +0.21 on LIBERO-PRO's positions / objects / paraphrases, +0.20 on LIBERO-PLUS
  (camera +0.44, robot initial state +0.25, language +0.25).
* **Against Flex-π alone, the VLM wins only where the objects move:** 0.59 vs 0.07 when LIBERO-PRO swaps their
  positions (Flex-π replays memorized motions). On LIBERO-PLUS they are level (0.95 vs 0.94), and in distribution
  Flex-π alone is better (1.00 vs 0.82). The VLM's moves come from the goal objects' positions (LIBERO's object state)
  and the image, which is what transfers when the layout changes.
* **Run length:** 90 steps in 21.8 hours, stopped by the 24-hour cap; the plateau rule (training and held-out 3-eval
  means no higher than 60 steps earlier + 0.02, from step 120) had not fired. The training rollouts' success rose
  from 0.61 to 0.84 (10-step means, temperature 1).

![Online RL curves](../assets/flexpi/online_rl_curves.png)

*Left: the evaluations during training (2 start states per task). Right: the training rollouts' success.*

**The training ran on a faulty server; only the final evaluations above are clean.** Four server bugs were found
after the run (all fixed; `tests/test_flexpi.py` covers the first two):

1. **Garbled frames from the wrong GL context.** robosuite renders into whichever GL context is current, so in a
   worker holding two task envs the first one drew into the second one's context (another scene's meshes from a
   misplaced camera) for every slot on that env. Fix: `libero_sim.make_current` before every use of an env.
2. **Dropped objects.** robosuite's Panda gripper accumulates its command outside the MuJoCo state (0.01 per
   substep), so slots sharing an env restored each other's finger targets: a held object was let go when another slot
   had opened its gripper. Fix: `libero_sim.snapshot` / `restore` keep it with the state.
3. **Rendering noise after an eviction.** An env evicted from a worker freed its GL objects in the context then
   current (another env's), which then rendered noise in about 1.5% of frames. Fix: `libero_sim.close_env` closes and
   collects an env with its own context current.
4. LIBERO-PRO's paraphrase suite (`libero_spatial_lan`) keeps the original instruction in its file names; the
   paraphrase is in its BDDL. During training the "PRO language" curve therefore measured the original instruction
   (marked * in the figure); the final evaluations use the paraphrase (`libero_sim.instruction`).

With the bugs, the same clone measured 0.40 on the main set instead of 0.64, and Flex-π's own policy 0.45 instead of
0.71 (its libero_object episodes dropped every object) and 0.68 instead of 0.94 on LIBERO-PLUS. The comparison during
training was between equally handicapped policies, but a clean rerun of the online RL (about 24 hours) was deferred
in favour of the offline phase.

**Cost per RL step** (one A6000 for the server's Flex-π and renderers, the other for vLLM and the trainer): about 14
minutes: rollouts 410–510 s (48 episodes of about 13 moves; each move 4–8 steered chunks, batched by the server at
about 0.23 s per chunk), the update 290–500 s (one sequence per turn, about 620 sequences); an evaluation of 96
episodes about 14 minutes every 10 steps. The clone: 60 behaviour-cloning steps in about 5 hours (64 straight-line
expert episodes per step, no Flex-π calls; the update dominates).

## Flex-π as an action-conditioned world model

The imagination probe above shows the released checkpoint ignores given actions. Making it a world model takes three
steps (`scripts/flexpi_collect.py`, `scripts/flexpi_wm_train.py`, then the probe again with `--adapter`):

1. **Data with varied actions.** An expert's action is a predictable function of the scene, so a model trained on
   expert data alone can predict the future without reading its actions. `flexpi_collect.py` drives the server with
   a mix of commands on the training tasks' demonstrations' initial scenes (demonstrations 0–44; 45–49 stay held out
   for the probes): 30% the demonstration's waypoints, 30% the same with Gaussian noise (3 cm) on every move, 30%
   exploratory (per move: a random 5–15 cm move, the expert's move turned 90–180° about the vertical, or the
   expert's), 10% Flex-π's own policy; every move executed by `trust` steering. The server records every executed
   action and every 4th step's frames (agentview, wrist), depth and state (`"record": true` start states,
   `/env/trace`).
2. **LoRA fine-tune with visual tokens reading the actions.** `vlmrl.flexpi.runtime.enable_action_conditioning` lets
   the future (non-first-frame) video, DINO and pointmap tokens attend to the action block of the joint mask. Training
   samples are 32-step windows (the first frame, the 32 executed actions, the 8 later frames at stride 4). On
   `--p-cond` (75%) of the samples the action stream is given clean (timestep 0) and visible, and only the visual
   flow-matching losses train; on the rest Flex-π's own joint objective (one-way mask, all four losses) keeps its
   policy, which the steering still uses. The losses are Flex-π's own (`_base_training_loss`: `noise - x0` targets,
   padded action channels masked, the config's loss weights). LoRA rank 16 on both MoT experts' attention and FFN
   Linears (Flex-π's own LoRA recipe); the encoders stay frozen; both GPUs (`torchrun`). Validation: the video loss of
   the action-conditioned mode with each held-out window's own actions against another window's, with the same noise.
3. **Rerun the probe.** Go criterion: imagined futures clearly closer to their own move's ground truth than to the
   other move's, and the end-effector readout well above 50%.

**Data collected:** 600 episodes on the 14 training tasks (179 clean, 184 DART, 180 exploratory, 57 Flex-π's own;
success 0.81 clean, 0.84 Flex-π's own, 0.04 DART, 0.01 exploratory), 201,380 executed steps (median 405 per episode:
the failures run to the 400-step budget), 7.7 GB; 43,702 32-step windows for training and 2,239 from 30 held-out
episodes. About 12 minutes per 60 episodes on a dedicated server (30 workers). (A first collection alongside the
behaviour cloning was discarded: its frames were garbled by the rendering bug above.)

**Result: no-go. The fine-tuned Flex-π still imagines the same future whatever actions it is given.** Three rounds
of fine-tuning, 4 samples per step on two A6000s (about 3.3 s per step):

| round | data | conditioning | steps | held-out video loss, own actions vs another window's | vs another branch's |
|---|---|---|---|---|---|
| released checkpoint | – | none | – | 0.1723 vs 0.1721 | – |
| 1 | 600 episodes | visual tokens attend to the action block | 1000 | 0.1198 vs 0.1198 (own lower in 46%) | – |
| 2 | 600 episodes | + Wan's action cross-attention (new action embedding) | +350 | 0.1193 vs 0.1193 (46%) | – |
| 3 | + 4,800 counterfactual branches (70% of the conditioned samples) | both | +250, +1325 | 0.0856 vs 0.0856 (52%) | 0.1291 vs 0.1291 (48%) |

The loss falls (0.172 → 0.086: the model adapts to the recorded scenes) but equally with the wrong actions. The
direct test: from the shared first frame of held-out branch groups, imagine each branch's executed 32 actions and
compare the imagined last frames. They differ by 1.1 mean absolute pixels from one branch to another (0.7 at the
round's step 400), where the real outcomes differ by 12.3; the imagined frame is no closer to its own branch's real
outcome than to another's (PSNR 19.62 vs 19.68 dB). The conditioning paths are live (gradients reach the action
embedding and both experts' adapters, and the imagined frames are no longer bit-identical across chunks), but at
this budget (about 11,700 samples, 3,000 steps in all) the model does not learn to use them: an observation and an
instruction already predict the recorded future, so reading the actions buys little loss. Even overfitting 27 branch pairs
(identical first frames, different futures) for 200 steps left the own-actions loss within 0.5% of another branch's
(own lower in 63–70% of the pairs).

Counterfactual branches (`flexpi_collect.py --branch 6`: from 800 recorded demonstration states, six different
moves each, executed by the straight-line controller, which needs no Flex-π calls: 4,800 branches in 47 minutes) are
the data such a model needs (the same observation followed by different futures); what is missing is compute:
action-conditioned video models are usually trained for tens of thousands of steps at batch sizes of 32 or more.

**Two findings from the attempt that matter for any imagined-move RL here:**

* **One open-loop chunk overshoots its move.** A steered 32-step chunk executed open loop (as imagination executes
  it) moves the hand a median 1.52× the commanded displacement (p10 1.03, p90 1.92; 33 expert moves): the linear gain
  model holds for the server's closed loop, which re-steers every 8 steps. `vlmrl.flexpi.wam.OPEN_LOOP` divides the
  steered displacement and steps by 1.85 (then 0.96× median), so an imagined move ends about where the simulator's
  execution of it would.
* **The simulator server recorded garbled frames** (rendering noise, about 1.5% of frames, 8–15% of files) until
  `libero_sim.close_env`: an env evicted from a worker must be closed and collected with its own GL context current.
  The training windows with garbled frames were left out (6,499 of 63,862).

## One-step offline VLM-RL through the world model

Long imagined horizons compound the world model's errors, so an offline episode is **one move**
(`configs/experiment/libero_flexpi_wam.yaml`, `env=libero_wam`, the world model served by `vlmrl.flexpi.wam`):

* **Start states** (`scripts/flexpi_starts.py`): every 20th step of the training tasks' recorded demonstrations
  (LIBERO's hdf5 files; 4,803 states, demonstrations 0–44 for training, 45–49 for the probes), rendered once (the
  simulator renders the recorded states; its physics never steps). Each carries what the VLM is told in the simulator
  at that state (the image, the gripper, the goal objects relative to the hand; exact, from the recorded state), the
  waypoint expert's move from there (the behaviour-cloning expert: `ref_action`), and its reference future: the same
  demonstration where that move ends (after the fingers move, for a grip change) and the demonstration's final frame.
* **The episode:** the VLM gives one move; Flex-π steers it into a chunk (`trust`) and the fine-tuned model imagines
  its 32 steps once (a grip change: a second, stationary chunk, as in the simulator); the outcome is scored and the
  episode ends. GRPO ranks the moves of each group (8 moves from the same state); 48 groups per step.
* **Rewards, task-agnostic per episode** (each start state carries its own target): `demo_sim` / `demo_patch`, the
  DINOv3 cosine similarity of the imagined outcome's agentview and wrist features to the demonstration's reference
  state (pooled / per patch); `goal_sim`, the same to the demonstration's final frame; `neg_depth_err`, the agentview
  depth difference to the reference state (from the imagined pointmap); `action_align`, the move against the expert's
  (no imagination). A learned **value head** (`scripts/flexpi_value.py`: γ^(moves to success) from frozen DINOv3
  features of demonstration states and collected episodes) is the long-horizon alternative, run as a separate arm:
  on Metaworld, a value head trained on the training tasks pulled held-out success down.
* **Evaluation:** full episodes, turn by turn, in the real simulator (the same sets as online RL: training tasks, held
  out, LIBERO-PRO, LIBERO-PLUS), against the clone, online RL and Flex-π's own policy.

**Which reward ranks single moves right** (`scripts/flexpi_reward_probe.py pairs`): from 6 held-out start states per
training task, 7 moves each (the expert's; turned 90° and 180° about the vertical; half and one and a half its length;
a random 5–15 cm move; the other grip), each steered into the chunk the world model's server would make and both
executed in the simulator from the restored state (the ground truth: how far the outcome is from the demonstration's
reference state, hand + goal objects + finger opening, in cm) and imagined. A pair is two moves of the same state
whose true outcomes differ by at least 2 cm; a reward ranks it right when the truly better move scores higher.

**Probe results** (84 held-out start states, 588 moves, 1,320 pairs; the world model here is the released checkpoint,
since no fine-tune passed the go criterion; `real/` scores the simulator's outcome of the same chunk, the ceiling a
faithful world model would reach):

| reward | on the simulator's outcome (`real`) | on Flex-π's imagined outcome (`wam`) |
|---|---|---|
| `demo_patch` (DINOv3 per patch, the demonstration's reference state) | **0.92** | 0.75 |
| `demo_sim` (DINOv3 pooled, the same) | 0.89 | 0.71 |
| `neg_depth_err` (agentview depth vs the reference) | 0.84 | 0.76 |
| `goal_sim` (DINOv3 pooled, the demonstration's final frame) | 0.58 | 0.51 |
| `action_align` (the move vs the expert's, no outcome) | 0.67 | – |
| VLM judge `ab` (Qwen3.5-4B, base: which outcome is closer to completing the task; both orders) | 0.51 (69% ties) | 0.50 (70% ties) |
| VLM judge `rlvlmf1` (RL-VLM-F's one-stage label) | 0.50 (91% ties) | 0.50 (99% ties) |

* **Similarity to the same demonstration's reference state is the right one-move reward:** on real outcomes it ranks
  92% of the pairs right (per patch better than pooled), task-agnostic (each start state carries its own target). The
  demonstration's final frame (`goal_sim`) barely ranks single moves (0.58): one move changes too little of the
  scene.
* **On the released checkpoint's imagination the same reward ranks 75%**, but for the wrong reason: Flex-π imagines
  its own plan whatever the chunk, and a move's length only selects which of its frames is the outcome. Pairs that
  differ in direction alone (the expert against the same move turned 90° or 180°) are at chance (0.55 and 0.50),
  where the real outcomes rank them 0.94 and 1.00.
* **The expert's move is not always the better one in one open-loop chunk:** against the same move at half length it
  ends closer to the reference only 26% of the time (before the overshoot correction above), so the probe's ground
  truth is the outcome, not the command.
* `action_align` ranks 0.67: it rewards the expert's direction exactly but cannot see that a half-length move of the
  right direction ends closer.
* **The VLM judges are at chance even on the simulator's sharp outcomes** (0.50–0.51, mostly ties): from a start
  frame and an outcome frame, Qwen3.5-4B cannot tell which of two single moves made more progress.

The learned value head (`scripts/flexpi_value.py`, the separate arm: validation correlation 0.87 with its targets,
success-vs-failure AUC 0.84 on held-out episodes) was not probed further: without an action-conditioned world model
there is nothing for it to score.

**Offline RL: not run.** Its go criterion (imagined futures closer to their own move's outcome than to another's)
failed, so the one-step GRPO through the world model (`configs/experiment/libero_flexpi_wam.yaml`, ready: start
states, the world model's server, the rewards) was not started. What would come next: (1) far more fine-tuning of
the action conditioning on counterfactual data (the branches are cheap to collect; the fine-tune is the cost); (2)
meanwhile, the same one-step recipe with the simulator as a perfect world model (one chunk from a recorded state,
the outcome scored by `demo_patch`), which would separate the reward and the one-move design from the world model's
fidelity.

## Flex-π as the world model of its own steered execution

The goal: one model that is both the steerable low-level policy (`trust` steering) and an imaginer of what its steered
execution of a command does, so a VLM can be RL-trained inside it and deployed with it. The LoRA action conditioning
above did not learn to read a 32-step chunk. Two other routes, both from the command rather than the actions:

1. **Imagine, then act** (`vlmrl/flexpi/imagine.py`): in Flex-π's joint regimes the action tokens attend to the whole
   visual future (trained with `p_jv = p_jd = p_jp = 0.5` and an independent noise level per stream), so the action
   expert is, in principle, a noise-aware inverse-dynamics model (IDM) of the future it is shown. Steer the imagined
   future toward the command (classifier guidance with the action expert as the classifier: its posterior-mean
   chunk at action noise 1, read out as a hand displacement, and a gradient step on the visual latents), then let
   the action expert act on that future. No new conditioning to learn, if the IDM reads the future.
2. **Command-conditioned imagination** (`vlmrl/flexpi/cond.py`): add the command (the hand's displacement per future
   latent frame, and the gripper; 8 numbers per frame) to the timestep embedding of every future-frame token of the
   video, DINO and pointmap streams, through a new MLP whose last layer starts at zero (how DiTs take class labels:
   the sum drives every block's AdaLN shift / scale / gate). Trained on `trust`-steered executions of varied
   commands (`flexpi_collect.py --branch K --branch-controller trust`, which records each branch's commands; labels:
   the commanded path, `cond.moves_command`), it imagines the outcome of the deployed controller's execution of a
   command; the execution itself stays `trust`, the policy that already works.

Commands can also be image-space targets (`vlmrl/flexpi/command.py`): a point or box in the agentview image (Qwen-style
0–1000 coordinates) resolves to the 3D point seen there (the simulator's depth when executing, the imagined pointmap's
when imagining), optionally `dz` above it, so every controller takes the same world-frame targets.

### Does the action expert read the future? (inverse dynamics)

`scripts/flexpi_imagine_act.py idm`: from counterfactual branch groups (one recorded state, up to six different
straight-line moves), the action expert acts on each branch's *real* 32-step future (its recorded frames encoded as
Flex-π's video / DINOv3 / pointmap latents), held at noise level s, in the joint regime. If it reads the future, the
acted chunk's displacement matches its own branch's real one.

| future noise s | acted move closer to its own branch's real move than to the others' | cos(acted, real displacement) | error, median (cm) |
|---|---|---|---|
| 0 (the clean real future) | 0.63 | 0.25 | 10.5 |
| 0.3 | 0.64 | 0.28 | 10.0 |
| 0.6 | 0.58 | 0.23 | 10.1 |
| 0.9 | 0.49 | 0.07 | 14.1 |
| 1 (no future: its policy) | 0.51 | 0.04 | 14.5 |

34 windows per level (10 branch groups; moves median 11 cm). **The action expert reads the future, but weakly**:
shown the real future it moves the right way more often than its policy does (0.63 vs 0.51), yet misses by about
10 cm on 11 cm moves. Flex-π's training put the video stream mostly at high noise (shift 6), so its action expert
mostly acts from the first frame and the instruction. Steering the imagination would therefore barely steer the
actions, and imagination and execution would not agree: route 1 needs an action expert trained to act on clean
futures (an IDM LoRA, `flexpi_cond_train.py --action-rank --p-idm`, switched off in the action-only path).
Route 2 keeps `trust` as the executor and needs no IDM.

### Command-conditioned imagination: does it learn?

`scripts/flexpi_cond_train.py`. Three conditioning paths, all zero-initialised so training starts from the released
model: the command features into the future tokens' timestep embeddings (`feat`); **command maps** (`maps`: the
commanded hand target drawn as a blob in the agentview and wrist frames with LIBERO's camera geometry,
`scripts/flexpi_cameras.py`, composited exactly as Flex-π composites its cameras and added to the future video and
pointmap tokens); both. Optional: LoRA on the video expert, a **pair difference loss** (two branches of one state with
the same noise: fit the difference of their futures, the part the command decides). Data: 2,400 `trust`-steered
branches of the training tasks with their commands recorded (6 per state, 400 states, demonstrations 0–44; about 1
minute per 48 branches with 24 simulator workers), the 4,800 straight-line branches, the 600 episodes. Two measures:
the video loss with each branch's own command against another branch's, the same noise (the own-vs-other gap; a
model that reads the command fits its own better), and the **imagination sensitivity** probe (`flexpi_imagine_act.py
steer --cond`: each branch's future imagined from the shared first frame and its own command, against every branch's
real future: hand readout and PSNR, own vs the others).

| run | groups (train / validation) | steps × samples | own-vs-other gap at noise 0.8 | own fits better | imagined hand own-closer | agentview PSNR own − other |
|---|---|---|---|---|---|---|
| `feat`, embedding only, lr 1e-3 | 8 / the same 8 | 100 × 6 | – (diverges: losses ×5) | – | – | – |
| `feat`, embedding only | 8 / the same 8 | 300 × 6 | 2–4% | 0.52–0.59 | 0.47 (9) | +0.17 dB |
| `feat` + LoRA r32 | 8 / the same 8 | 300 × 6 | 0.2–0.5% | 0.52–0.67 | 0.47 (9) | +0.09 dB |
| `maps`, embedding only, + pair loss | 8 / the same 8 | 2,000 × 6 | 1.0% | 0.78 | 0.48 (27) | +0.01 dB |
| `both`, embedding only, + pair loss | 8 / the same 8 | 2,000 × 6 | **7.7%** | **0.93** | 0.48 (27) | +0.05 dB |
| `both` + LoRA r32 + pair loss, all data | 1,001 / 48 held out | 5,000 × 32 | 0.04% | 0.50 | – | – |

(Branches in brackets.) **The command lowers the loss a little but does not change what is imagined.** On the
training groups themselves the embedding-only runs come to fit the own command better (up to 0.93 of the pairs, a
7.7% gap at high noise), but the futures sampled from noise are no closer to their own branch than to the others' (hand
0.48, PSNR within ±0.07 dB). With LoRA and all the data the model reduces its loss without the command (its held-out
video loss even rises, 0.39 → 0.51 at noise 0.5) and the gap stays at zero. The one gain: the action expert, reading
the LoRA-adapted futures, became a better inverse-dynamics model (own-closer 0.83 on real futures, from 0.63).

**The go / no-go in the simulator** (`flexpi_imagine_act.py sim --methods cond_trust`, the 5,000-step model: each
command's future imagined, against `trust`'s real closed-loop execution of the same command; Flex-π as released
executes):

| states | moves | `trust` end error (cm) | imagined hand own-closer | agentview PSNR own / other (dB) |
|---|---|---|---|---|
| training (libero_spatial 0, 2, 4, 6) | 16 | 2.7 | 0.44 | 23.3 / 23.4 |
| training (libero_object 0, 2, 4, 6) | 16 | 2.8 | 0.56 | 24.7 / 24.8 |
| held out (libero_spatial 7–9) | 12 | 2.8 | 0.50 | 24.0 / 24.0 |
| held out (libero_object 7–9) | 12 | 2.7 | 0.58 | 22.6 / 22.3 |
| LIBERO-PRO positions (libero_spatial_swap) | 16 | 2.8 | 0.44 | 22.6 / 22.7 |
| LIBERO-PRO positions (libero_object_swap) | 16 | 2.8 | 0.56 | 24.1 / 24.1 |
| released Flex-π, free imagination (reference) | 24 | 2.8 | 0.50 | 22.1 / 22.1 |

Contact moves (`flexpi_imagine_act.py contact`: along a scripted pick-and-place of each task's first goal, the scripted
move and the same turned 90–180°, both executed by `trust` and imagined; the goal object located by template matching
in the composite's agentview, the same locator on real and imagined frames): over 72–96 moves per set, the imagined
hand is 12–24 cm from the real one (own-closer 0.41–0.68); on the 13–57 moves per set where the object really moved
over 2 cm, the imagined object is 13–22 cm off and no closer to its own move's outcome (own-closer 0.00–0.58). The
locator is exact on unmoved objects (0.2–0.8 cm on real frames) and unreliable on held ones (5–25 cm), so the object
numbers of contact moves are rough; the hand and PSNR say the same.

**Fallback 1: high-noise visual sampling** (after π1: a noise-skewed video schedule makes the model predict the future
from its conditioning instead of refining nearly clean frames). The visual streams' training noise drawn in [0.7, 1]
(`--vis-min 0.7`) changes the picture: on the same 8 training groups (trust branches; 38 branches probed), 2,000 steps:

| run (noise ≥ 0.7) | gap at noise 0.9 (own fits better) | imagined hand own-closer | agentview / wrist PSNR own − other | acted chunk own-closer |
|---|---|---|---|---|
| `both`, embedding only, + pair loss | 17% (0.95) | 0.62 | +0.9 / +0.8 dB | 0.63 |
| the same, sampling shift 12, lr 3e-4 | 22% (0.92) | 0.65 | +1.0 / +1.1 dB | 0.65 |
| `maps` only | 10% (0.90) | 0.53 | +0.5 / +0.4 dB | 0.50 |
| `both` + LoRA r16 + pair loss | 15% (0.95) | 0.63–0.65 | +2.6 / +3.1 dB | 0.69–0.76 |

**Fallback 2: a goal slot** (`--cond-mode goal`: the start frames with a disc where the hand should end, red open /
blue closed, encoded as Flex-π encodes its first frame and appended as one more clean latent frame, which the future
frames and the action expert attend to; LoRA r16): 0.60 hand own-closer and +0.7 / +0.4 dB at Flex-π's own noise
levels; **0.68 and +2.8 / +2.2 dB with noise ≥ 0.7** (acted chunk 0.67–0.69); with the pair loss or rank 32, chance.
These are training groups (train = validation): they show the command can move the imagination, not that it
generalizes.

**Scaled to all the data** (trust and straight branches and episodes, 1,001 groups; 48 held out; noise ≥ 0.7; 2,500
steps × 16 samples on 4 L40S each; A = `both` + LoRA r16 + pair loss, B = goal slot + LoRA r16). On held-out states the
command barely matters:

| run | own-vs-other gap at noise 0.9 | own fits better, by step (250 / 1000 / 1500 / 1750 / 2000 / 2500) | held-out video loss at 0.5 | inverse dynamics on real futures |
|---|---|---|---|---|
| A | 0.2–0.5% | 0.48 / 0.57 / 0.60 / **0.65** / 0.60 / 0.53 | 0.24 → 0.31 (rises) | 0.63 → 0.73 |
| B | −0.1% | 0.44 / 0.48 / 0.49 / 0.50 / 0.47 / – | 0.18 → 0.16 | 0.60 → 0.69 |

(The node's 20-hour limit ended the job before its held-out imagination, simulator and contact probes ran; the
checkpoints every 500 steps are kept.) A's use of the command on held-out states peaks mid-run while its held-out loss
rises throughout: it fits the ~1,200 training states' commands instead of a general rule.

### Conclusion: Flex-π is not the world model of its own steered execution, at this budget

* **The released checkpoint cannot imagine given moves** (its visual streams never read the actions), and **its
  action expert reads the future only weakly** (0.63 own-closer on real futures), so steering the imagination does not
  steer its actions.
* **Taught to read a command, it fits it without imagining it.** Over about 240 L40S GPU-hours of fine-tuning
  variants (command features, command maps, a goal slot; LoRA and embedding-only; a pair difference loss; 300–5,000
  steps; the earlier action LoRA besides), one change made the *imagined* future follow the command: drawing the
  visual noise from [0.7, 1] (π1's noise-skewed video schedule). On training states, 0.62–0.68 of the imagined hands
  then end closer to their own command's real outcome than to another's, with +2–3 dB PSNR: below the 0.8 bar even
  there.
* **It does not generalize.** On held-out states the loss barely depends on the command (gap ≤ 0.5%; own fits
  better at most 0.65, at step 1,750, then 0.53 by step 2,500 while the held-out video loss rises): **data-limited and
  recipe-short.** The scaled runs' held-out imagination, simulator and contact probes did not run (the node's time
  limit ended the job after training). The 5,000-step model without the high-noise schedule imagines at chance in
  the simulator on training, held-out and LIBERO-PRO states (hand own-closer 0.44–0.58) and on contact moves (object
  own-closer 0.00–0.58).
* **The untried lever** is many more counterfactual states (trust branches cost about 1 minute per 48 on 24 simulator
  workers; the runs here had about 1,200 states), with recipe A retrained on them.
* **What stays:** Flex-π's `trust` steering is the baseline controller, and the executor when another model imagines
  (released weights: adapters never touch the executed path); the online VLM-RL results above; and the tools
  (`vlmrl/flexpi/cond.py`, `imagine.py`, `command.py`, the probes) for any world model behind the same command
  interface. Offline RL inside Flex-π (`experiment=libero_flexpi_cond`, ready) was not started.

### Trust-steered counterfactual data for world models

For a world model of the deployed controller (Flex-π's `trust` executes, another model imagines): 24,000 branches from
4,000 recorded demonstration states (libero_spatial and libero_object tasks 0–6, demonstrations 0–44; no held-out task,
LIBERO-PRO or LIBERO-PLUS state), six commands each (the waypoint expert's, random, turned 60–180°, the other grip;
then a random one), every command executed by `trust`. The server records each native 20 Hz action, the hand, every
scene entity's position and the gripper's MuJoCo contacts with each entity after every step, success, and the frames
every 4 steps. `scripts/flexpi_native.py` converts the traces into the native chunk WAM's shards (exactly its keys;
the entities, contacts and commands in a sidecar `<shard>.npz.extras`), `scripts/flexpi_native_check.py` validates them.

| | |
|---|---|
| traces / states | 24,000 / 4,000 (6 branches each, no incomplete group) |
| rows (5 Hz) / native steps (20 Hz) | 337,102 / 1,252,408 |
| shards | 99 (3.6 GB; the raw traces 64 GB) |
| rows with gripper–object contact / an object moving over 0.5 cm | 0.55 / 0.38 |
| traces touching an object / moving one over 1 cm / reaching success | 0.67 / 0.61 / 0.35 |
| collection | 2.7 h on one 8×L40S node (4 servers, 104 simulator workers); conversion 10 min |

### Running the world-model probes

```bash
# inverse dynamics and guided imagination on counterfactual branches (no simulator)
python scripts/flexpi_imagine_act.py idm $FP --data <branches> --groups 30 --every 26 --out idm.jsonl
python scripts/flexpi_imagine_act.py steer $FP --data <branches> --scales 0 0.1 0.3 --readout ee_readout.pt --out steer.jsonl
# trust-steered branches (the deployed controller's executions of varied commands, the commands recorded)
python scripts/flexpi_collect.py --url http://localhost:8790 --tasks libero_spatial:0-6 libero_object:0-6 \
    --episodes 2400 --branch 6 --branch-controller trust --demos 45 --out <trust branches>
# command-conditioned imagination: learnability (overfit a few groups), then the run
python scripts/flexpi_cond_train.py $FP --branches <branches> --overfit 8 --steps 300 --rank 0 --cache 64 --out of.pt
torchrun --standalone --nproc-per-node 8 scripts/flexpi_cond_train.py $FP --branches <trust branches> <branches> \
    --episodes <episodes> --steps 6000 --accum 3 --rank 32 --out cond.pt
# consistency in the simulator: the conditioned imagination of a command vs trust's real execution of it
python scripts/flexpi_imagine_act.py sim $FP --cond cond.pt --libero-root <LIBERO-PRO> --readout ee_readout.pt \
    --suites libero_spatial libero_object libero_spatial_swap --tasks 0 3 8 --methods cond_trust trust_mover --out sim.jsonl
# the world model for offline VLM-RL (several imagined moves per episode)
python -m vlmrl.flexpi.wam $FP --cond cond.pt --starts <starts> --value value.pt --port 8791
```

On a shared machine, `FLEXPI_MEM_GB` caps a Flex-π process's GPU memory and `FLEXPI_MMAP=1` memory-maps the
checkpoint (`vlmrl.flexpi.runtime.limit_memory`); the simulator workers' EGL renderers are outside that cap (about 1 GB
each).

## Our world-action model on LIBERO

Instead of making Flex-π a world model, train our own (`vlmrl/wam`, the Metaworld WAM: `docs/wam.md`) on LIBERO. It is
action-conditioned by construction (every step is conditioned on the given move) and learns from data with diverse
moves collected in the simulator. Flex-π drops out: the VLM's moves are executed by LIBERO's straight-line OSC
controller in data collection and in the simulator evaluations (deterministic given the state, about 5x cheaper than
`trust`, and what the clone was trained with).

**Data** (`scripts/libero_wam_collect.py`, the `vlmrl.wam.data` episode format: agentview 256x256 upright, hand xyz
(cm, world) + gripper opening, the BDDL goal's first object and its target relative to the hand in the move frame,
the move, the waypoint expert's move, LIBERO's success): every LIBERO task except the held-out ones (LIBERO-90 and
libero_spatial 0–6, libero_object 0–6, libero_goal 0–9, libero_10 0–9: 124 tasks; never libero_spatial / object 7–9,
LIBERO-PRO or LIBERO-PLUS), 250 episodes each from demonstrations 0–44 (45–49 stay out for the probes). Starts: a
demonstration's initial scene (35%), a benchmark start state with a demonstration retargeted to it (35%), or a
demonstration's recorded state mid-way, 4 episodes from each such branch point with a varied first move (30%).
Policies: half the episodes task-agnostic play (`PlayPolicy`: carry / push / poke a scene object drawn per episode),
half the waypoint expert with `NoiseMix` noise and random moves. Moves up to 15 cm, at most 20 turns (30 for
LIBERO-90 / libero_10). **31,000 episodes, 630,890 transitions, about 4,500 successes (14%), 51 GB, in 3.7 hours on 62
processes.** Task metadata (instruction, goal object, target): `libero_wam_collect.py --meta`.

**Training** (`scripts/wam_train.py`, the Metaworld recipe unchanged; one A6000): the VAE (256x256 → 8x32x32 latents,
20,000 steps, 15 min: 26.6 dB on held-out frames), then the WAM at d768 / depth 12 / 12 heads with the value head
(132M parameters; batch 128, 50,000 steps at 0.38 s, 5.3 hours; moves clipped to 15 cm). Its validation (512 held-out
transitions) at 5k / 25k / 50k steps: latent MSE 0.426 / 0.342 / 0.284 (repeating the frame: 0.412), hand error 3.3 /
1.7 / 1.2 cm, goal object 2.9 / 1.6 / 1.2 cm, value MAE 0.049 / 0.043 / 0.035.

**Go / no-go probes** (`scripts/libero_wam_probe.py`, before any RL). Start states: for the training tasks, recorded
states of demonstrations 45–49 (never in the WAM's data); for the held-out tasks (libero_spatial / object 7–9) and
LIBERO-PRO's position swaps of the training tasks, zero-shot (the swaps: benchmark start states, a demonstration
retargeted to them). From each state, 7 moves (the waypoint expert's; turned 90° / 180°; half / one and a half its
length; a random 5–15 cm move; the expert's with the other grip), each executed in the simulator by the straight-line
controller as one full move (as a WAM step is defined) and then the waypoint expert finishing the task (at most 15
moves): the ground truth is **success, then fewer moves to success**; a second truth is how far the outcome (hand +
goal objects) is from where the expert's own move lands. The WAM imagines each move once from the same observation.
A reward ranks a pair right when it prefers the truly better move (pairs whose truth differs; a tie counts half);
`real/` scores the simulator's outcome, the ceiling a faithful WAM would reach.

**Probe results** (the final WAM; 8 states per task; pairs against the success-then-moves truth):

| | training tasks | held-out tasks (zero-shot) | LIBERO-PRO positions (zero-shot) |
|---|---|---|---|
| states / moves / pairs | 112 / 784 / 1,268 | 48 / 336 / 569 | 112 / 784 / 596 |
| the expert finishes after the probed move (success) | 0.74 | 0.68 | 0.41 |
| *sensitivity:* imagined frame closer to its own move's outcome | 0.88 | 0.81 | 1.00 |
| PSNR to its own / the other moves' outcomes / repeating the start frame (dB) | 22.5 / 21.3 / 22.4 | 22.1 / 21.4 / 22.3 | 25.2 / 23.3 / 24.9 |
| predicted hand closer to its own outcome (error, own / other, cm) | 0.99 (1.4 / 7.5) | 0.99 (1.8 / 7.9) | 1.00 (0.8 / 13.7) |
| goal object, when the move moved it (position error, own / other, cm) | 0.88 (3.2 / 9.2) | 0.87 (3.6 / 9.6) | – (first moves move nothing) |
| *rewards (imagined / real outcome):* the value head | **0.73** | **0.68** | 0.79 |
| value, then object, then reach (`pref_wam_value_reach`) | **0.73** | **0.69** | 0.82 |
| object, then reach (`pref_wam_obj_reach`) | 0.61 / 0.63 | 0.64 / 0.66 | **0.87** / 0.89 |
| object distance to its target (`pref_wam_obj`) | 0.55 / 0.57 | 0.58 / 0.58 | 0.49 / 0.50 |
| success head | 0.51 | 0.48 | 0.73 |
| `demo_patch` (DINOv3 per patch vs the demonstration's state where the expert's move ends) | 0.51 / 0.66 | 0.51 / 0.68 | – |
| `action_align` (the move vs the true expert's; no outcome) | 0.72 | 0.69 | 0.92 |

* **Go.** The WAM imagines the given move: its predicted hand is closer to that move's real outcome than to any
  other move's 99–100% of the time, the moved object 87–88%, the frame 81–100%, on held-out tasks and LIBERO-PRO's
  swapped scenes as on the training tasks. Rewards on its predicted state are within 0.02 of the same rewards on the
  simulator's outcome.
* **The pixels are its weak part:** imagined frames are no closer to the real outcome (PSNR) than the unchanged start
  frame, and `demo_patch` on them is at chance (0.51), where on real outcomes it ranks 0.66–0.68 (0.85–0.88 against
  the reference-distance truth). Rewards on the predicted state need no pixels.
* **The value head ranks one-move pairs about as well as the true expert's move does** (0.73 / 0.68 against
  `action_align`'s 0.72 / 0.69), and it is the only outcome reward that prefers a grasp to the same move without it
  (expert vs other grip: 0.78 on the training tasks; object distance 0.43, object + reach 0.47): one move of grasping
  never moves the object, so object-distance rewards cannot credit it (on Metaworld, one-step `pref_wam_obj` learned to
  skip grasps: 0.89 / 0.35 → 0.24 / 0.23). On LIBERO-PRO's first moves (approaches from the benchmark start) reach
  ranks best (0.87).
* No outcome reward prefers the expert's move to the same move one and a half times as long (0.43–0.63 on the training
  tasks): overshooting by 50% rarely costs the expert's finish anything.

The arms (`configs/experiment/libero_wam.yaml`, one imagined move from recorded states of the training tasks'
collected episodes, 48 groups of 8 per step, from the clone): **`pref_wam_value_reach`** (primary) and
`pref_wam_obj_reach`; plain `pref_wam_obj` is not run.

**One-step RL** (Qwen3.5-4B LoRA from the clone, GRPO, lr 2e-6; evaluation: 96 greedy episodes on the main set
every 10 steps in the simulator, the straight-line controller executing the moves; run to the plateau rule):

| step | `pref_wam_value_reach`: main | training tasks | held-out | `pref_wam_obj_reach`: main | training tasks | held-out |
|---|---|---|---|---|---|---|
| 0 (the clone) | 0.63 | 0.89 | 0.67 | 0.68 | 0.89 | 0.50 |
| 40 | 0.58 | 0.82 | 0.67 | 0.26 | 0.39 | 0.17 |
| 80 | 0.69 | – | – | 0.20 | – | – |
| 120 (plateau) | 0.66 | 0.79 (step 100) | 0.58 (step 100) | 0.16 (step 110) | 0.32 (step 100) | 0.17 (step 100) |

* **Value-first holds the clone's level and does not improve it** (main set 0.63 → 0.66 at the plateau, within the
  ±0.05 of 96 episodes); **object-then-reach collapses** (0.68 → 0.16).
* **Both learn to stop changing the gripper in imagination:** the share of imagined moves that open or close the
  gripper falls from 0.25 to 0 by step 50–70 (in the simulator's evaluations it stays at 0.3, the clone's habit). A
  one-move episode cannot show what a grasp is for, so even the value head's preference for grasping (0.78 in the
  probe) is not enough once the policy finds moves the heads like more.
* The multi-move variant (4 imagined moves per episode, `wam_max_turns=4`) was run by the coordinator; see the
  records. These runs motivate the next WAM: the executor here is a straight line and the WAM imagines it, so neither
  RL nor deployment gets a skilled low-level policy.

## The WAM we deploy: one model that steers and imagines

Flex-π is a strong, steerable low-level prior that cannot imagine; the turn-level WAM above imagines, but what it
imagines is a straight-line controller. The deployed WAM is **one network that is both the steered low-level policy
and the imaginer of its own steered execution**, so VLM-RL can run inside the model that is later deployed
(`vlmrl/wam`, extended rather than forked: `vlmrl/wam/native.py`, `vlmrl/wam/native_wam.py`).

**Model.** `WAMDiT` with `chunk > 1`: the action is a chunk of H = 16 of LIBERO's native 7-D OSC actions (20 Hz,
0.8 s), one token per step; two cameras (agentview and wrist, 128x128, VAE latents 8x16x16 each, patched with the
same projection plus a camera embedding); the 14-D state (hand cm, axis-angle, fingers, the BDDL goal's first object
and its target, cm). The same denoiser, with separate observation / action timesteps, is

* the **policy**: p(chunk | the last two observations a chunk apart, the previous chunk, instruction, steering, state);
* the **world model**: p(the observation a chunk later (both frames, the state readouts), success, value | the
  observation, the chunk).

**Steering inputs** (additive conditioning, each absent = zeros, so the unsteered policy is the same network):
(a) a 3-D hand target (the remaining displacement, cm, plus grip); (b) the same target as a point in the agentview
image (u, v, plus grip): the camera is known in the simulator, and VLMs ground natively in image coordinates;
(c) a slot for a few discrete codes (`code_slots`, `code_vocab`; e.g. a VLM's action tokens decoded by the WAM), not
trained yet: every input enters through its own MLP whose last layer starts at zero, so (c) can be added to the
trained model with `load_state_dict(strict=False)` without changing it until it is trained. All three are labelled
by hindsight from the same segments: the steering of a chunk is where the hand (and the grip) actually was 1–4 chunks
later; 20% of policy samples are unsteered. Classifier-free guidance on the steering input is available at sampling.

**Executing a VLM move** (`Mover` methods `wam`, `wam2d`, `wampolicy`; the simulator server's `--wam`): a closed loop
of steered chunks, each re-conditioned on the remaining displacement, until the hand is within 1 cm and the gripper is
commanded as asked, or 4 chunks are done; the move's grip is part of the command. **Imagining it**
(`imagine_moves`): the same loop with the world mode supplying each next observation.

**Data** (`scripts/libero_native_collect.py`, rows every 4 native steps with the 4 actions after them; frames JPEG;
training tasks only: LIBERO-90 and libero_spatial / object 0–6, goal 0–9, 10 0–9, demonstrations 0–44, never the
held-out tasks, LIBERO-PRO or LIBERO-PLUS):

| source | traces | rows | labels |
|---|---|---|---|
| LIBERO's human demonstrations (recorded states rendered; the last row simulated) | 5,580 | ~210k | policy (steered and unsteered) |
| Flex-π-steered episodes and counterfactual branches (the Phase B traces; goal objects by re-simulating their actions; traces whose replayed hand drifts > 1 cm dropped) | 2,487 | 62k | policy |
| branches from demonstration states: demo actions + noise, smooth random actions, straight-line moves to random targets (48 steps) | 16,740 | ~220k | world; straight-line chunks also label steered policy samples |
| task-agnostic play (carry / push / poke a random scene object, straight-line moves) | 2,480 | ~100k | world; steered policy samples |

**Training** (`scripts/wam_train.py wam native=true`, one A6000, latents in host memory): the VAE (128x128 → 8x16x16
per camera), then `big_h16`: d768 / depth 12 / 12 heads with the value head (134M parameters), chunk 16, hindsight
targets 1–4 chunks ahead, camera dropout 0.2, batch 128, 80,000 steps.

**Go / no-go #1, the steered policy** (`scripts/flexpi_steer_eval.py` with `--wam`; held-out demonstrations 45–46):
the learned steering stops short of its targets; projecting the chunks while they are sampled (`wamtrust`: Flex-π's
recipe, a 3 cm ball around the remaining displacement under the OSC gain model; `wamproject`: onto it exactly) reaches
(median 2.3 cm, 0.96 within 3 cm on random targets) but does not finish tasks: demo waypoints 0.40–0.55 (bar 0.9),
LIBERO-PRO swaps 0.1–0.4 (bar 0.7). Flow-reversal steering (Tang et al. 2026: the policy's own chunk with its xyz on
the straight path, inverted by the deterministic sampler and denoised again) reached less and finished less.

**Go / no-go #2, imagining its own steered execution** (`scripts/libero_native_probe.py`): the hand is imagined well
(about 3 cm, closer to its own command's outcome in 0.95–1.0 of cases), the goal object under contact is not: closer
to its own command's outcome in 0.5–0.6 of moves (bar 0.8), and no scorer of the imagined outcomes ranks the
commands like the truth (success after the expert finishes, then fewer moves) in 0.7 of pairs. The error
decomposition (the world model's one-step error, its error with the real chunks fed in turn, the closed loop's)
showed compounding (object 3.2 → 7.1 cm over 5 real chunks).

**What did not fix it.**

* *Advantage conditioning* (π1-style: per-task quantiles of A = v − v_prev / γ from the WAM's own value head as a q
  input with 15% dropout, every chunk a policy label; with observation noise skewed high and contact weighting for
  the world samples; 30,000 steps): object error 12.6 → 9.4 cm but own-closer unchanged, and the unsteered policy
  fell from 0.53 to about 0.2 on the waypoint tasks at every q (dropped, 0.5, 0.8, 1.0). An ablation with only the
  advantage labels reproduced the fall: making every chunk (exploratory, branch, play) an unsteered label dilutes the
  demonstration prior. The q input carried almost no signal.
* *Self-forcing* (`p_rollout`: a quarter of every batch are world samples whose context is the model's own rollout of
  the 1–4 real chunks before them, the loss on the last; original labels, contact weighting; 15,000 steps from
  big_h16): the open-loop error no longer compounds (object after 4 own chunks 5.2 → 2.8 cm; in the probe 3.8 → 3.6
  cm over 5 real chunks) and the prior stayed (validation action error 0.062 → 0.064), but contact own-closer stayed
  0.55 / 0.58 (training / held-out tasks). The commands' real outcomes differ by a median 5.8 cm, the imagined error is
  5.7 cm, and even where outcomes differ by more than 10 cm own-closer is 0.60: imagination does not separate the
  commands' contact outcomes.
* *Closing imagination's loop on the plan* (`imagine_moves(track="plan")`: the commands from the gain model's dead
  reckoning instead of the imagined hand, so imagination runs as many chunks as reality): no change (0.56).

The object-then-reach scorer on the **real** outcomes ranks only 0.60 / 0.69 against this truth, below the bar even
with perfect imagination.

**Counterfactual contact data from the executor itself** (`libero_native_collect.py --source wammoves`): from
recorded states of demonstrations 0–44 of the 122 training tasks (LIBERO-90's milk / orange-juice tasks, which
duplicate held-out libero_object 7 / 9, left out), the probe's 7 commands executed by the WAM trust-steered and then
finished by the straight-line controller: 17,080 traces (7.9 GB, ~2.8 h on 8 processes), world-only for the policy
and value labels for the heads (success under that finisher, the probe's truth). A 10,000-step fine-tune on them
(self-forcing, original labels; `cf_contact`):

* **Given the executed chunks the world model now tells the commands' contact outcomes apart**: closer to its own
  command's outcome in 0.77 / 0.85 of contact moves (training / held-out tasks), 0.93 / 0.87 of pairs whose real
  outcomes differ by more than 5 cm and 0.98 / 0.95 above 10 cm.
* **Closed-loop imagination does not** (0.56 / 0.66; 0.59 / 0.64 above 5 cm): the imagined executor runs 3.3 chunks
  where the real one stops after 1.2–1.8 (the imagined hand, about 3 cm off, rarely lands inside the 3 cm stop ball),
  so it keeps pushing the object. Starting every policy sample from the same noise (`fixed_noise`: the first chunk
  is then the real one) does not change this (0.56 / 0.64).
* **The value scorer's ceiling** (the success and value heads on the real outcomes) rose from 0.66 / 0.67 to
  0.71 / 0.71, at the bar; on imagined outcomes the same scorer ranks 0.55 / 0.50.
* The unsteered policy fell to 0.25 on the waypoint tasks: wammoves are 63% of the transitions, so the policy saw
  fewer labelled rows (`split_batch` keeps the policy's share fixed for the next round).

## Cosmos3-Edge as the world-action model

[NVIDIA Cosmos3-Edge](https://huggingface.co/nvidia/Cosmos3-Edge) is the fallback track for the deployed WAM: a 4B
Mixture-of-Transformers (an autoregressive text tower and a diffusion tower over Wan-2.2 VAE latents and action
tokens) that does action-conditioned forward dynamics, inverse dynamics and (post-trained) policy generation, with
DROID / Franka among its embodiments (OpenMDW-1.1). The question here (phase 1, the go / no-go): **zero-shot, does it
imagine the outcome of the actions it is given on LIBERO?** Go: the imagined future closer to its own branch's real
outcome than to the other branches' in at least 0.8 of cases, and clearly above chance on contact moves.

**Result: no-go zero-shot.** Its LIBERO action slot is untrained, so LIBERO goes through the DROID Franka domain.
Once the action frame is the one its own inverse dynamics reads LIBERO in, it imagines the given hand motion **in the
wrist view** (own-closer 0.74 on training tasks, 0.74 held out, 0.75 under LIBERO-PRO's swaps; 648 branches), but
**not in the third-person views**: agentview and sideview 0.52–0.58, the tracked hand 0.57–0.61, the tracked object
0.51–0.53, and contact moves no better (wrist 0.68–0.74). It does not imagine the gripper either (a move against the
same move with the other grip: 0.52). Even on DROID, its training embodiment, only its wrist view follows the
actions.

### How LIBERO actions reach the model

* **Its LIBERO domain is untrained.** Cosmos3 has one action projection per embodiment domain
  (`action_proj_in` / `action_proj_out`, 32 slots). In the released checkpoint the LIBERO slot (5) has zero bias and
  initialization-level weights, like the unused slots; trained slots: AV (1), camera pose (2), hand pose (3), UMI (6),
  Bridge (7), DROID / RoboMIND-Franka (8), dual Franka (12), UR (13), AgiBot (15), Fractal (20). (cosmos-framework
  ships a LIBERO loader and policy fine-tuning recipes for it, but the base model never learned it.)
* **So LIBERO goes through the DROID Franka domain** (`droid_lerobot`), with its rows as cosmos-framework's
  `DROIDLeRobotDataset` builds them (`vlmrl/cosmos/actions.py`): the end-effector pose at 15 fps (LIBERO's 20 Hz hand
  poses interpolated), post-rotated into an OpenCV-style frame, per-frame deltas `T_i^-1 T_{i+1}` (translation, rot6d),
  the gripper (1 open, 0 closed), quantile-normalized with DROID's statistics and clamped; chunks of 16 actions
  (17 frames), two chunks chained autoregressively for a 44-step move. The conditioning frame is DROID's
  `concat_view` (`vlmrl/cosmos/canvas.py`): the wrist camera on top (640 x 352), the agentview and LIBERO's `sideview`
  below at half size, each rendered at its slot's size (no cropping). The model card's sampler: 30 UniPC steps, flow
  shift 10, no guidance; about 3 s per chunk on an L40S.
* **The pipeline is right in-domain.** On NVIDIA's bundled DROID episode (`scripts/cosmos_droid_check.py`, 20 windows
  of 16 actions): inverse dynamics recovers the true rows (fitted rotation the identity, scale 0.94, R^2 0.97), and
  forward dynamics follows the given actions in the wrist view: with the true actions the imagined frame 16 is closer to
  the real one than with another window's actions in 20/20 windows (reversed actions: 19/20, DINO). The two exterior
  views are at chance even there (0.45–0.60): the model's action conditioning shows mainly as wrist-camera ego-motion.
* **The action frame for LIBERO, measured.** The natural frame (the wrist camera's own OpenCV frame, which is what
  cosmos-framework's LIBERO loader uses; `frame="hand"`) gives chance-level imagination (below). Inverse dynamics on
  LIBERO videos (`scripts/cosmos_idcal.py`: 14 training-task groups rendered every step, 2,688 frame pairs) shows how
  the model reads LIBERO motion: consistently (per-axis correlation 0.83–0.86, R^2 0.70 with a fitted rotation,
  0.63 x the true speed) but in a frame turned 180 degrees about the wrist camera's optical axis and tilted about 20
  degrees (`frame="fit"`; R^2 0.01 for the natural frame). Its gripper reading is weak (mean prediction 0.60 for open,
  0.67 for closed).

### Data: counterfactual branch groups

`scripts/cosmos_branches.py` (LIBERO's simulator, Flex-π's environment): from one simulator state, six moves (the
waypoint expert's next move, the expert's turned 60–180 degrees about the vertical twice, two random 4–15 cm moves, the
expert's with the other grip), each executed by the straight-line controller for 44 native steps (the hand holds at
the target once there; the gripper changes there). Recorded every step: the hand pose, the fingers, every scene
object's position, the executed actions; every 4 steps, the renders each canvas needs and the hand / objects / robot
points projected into them. A branch is a *contact* move when some object moved by more than 1 cm.

| split | states | branches | contact | start states |
|---|---|---|---|---|
| calibration (choosing the conversion) | 14 | 84 | 36 | libero_spatial / libero_object 0–6, demonstrations 45–49 (random recorded step) |
| training tasks | 56 | 336 | 139 | the same tasks, another seed |
| held-out tasks | 24 | 144 | 84 | libero_spatial / libero_object 7–9, demonstrations 0–49 |
| LIBERO-PRO position swaps | 28 | 168 | 41 | `*_swap` 0–6 benchmark starts, after 0–2 scripted pick-and-place moves |

The earlier Flex-π branches (`flexpi_collect.py --branch 6`) were not used: some of their files have garbled frames
(the server's rendering bug above), they record no object positions (no contact label) and frames only every 4 steps.

### Results

`scripts/cosmos_probe.py imagine` rolls out every branch's executed hand trajectory from the group's shared first
frame with the same seed (so only the actions differ); `score` compares the imagined views with the real renders
40 steps on (2 s, the second chunk; 20 steps gives the same picture): own-closer over ordered branch pairs (chance
0.50; pairs = branches x 5), on DINOv2 patch features (LPIPS and pixel distances agree), and readouts that track
the hand and the moved object (CoTracker3) from their projected start positions through the imagined agentview.
Cost: 37 s per group (6 branches x 2 chunks) on an L40S; everything here took one 4 x L40S node under two hours.

**With the fitted frame** (`--frame fit`, translations at their true scale; chosen on the calibration split):

| own-closer, all / contact / free moves (40 steps) | training tasks (336 branches, 139 contact) | held-out tasks (144, 84) | LIBERO-PRO swaps (168, 41) |
|---|---|---|---|
| agentview, DINO | 0.53 / 0.52 / 0.54 | 0.54 / 0.53 / 0.56 | 0.55 / 0.61 / 0.53 |
| agentview, LPIPS | 0.56 / 0.54 / 0.58 | 0.52 / 0.50 / 0.55 | 0.57 / 0.60 / 0.56 |
| **wrist, DINO** | **0.74** / 0.74 / 0.75 | **0.74** / 0.69 / 0.81 | **0.75** / 0.68 / 0.78 |
| sideview, DINO | 0.52 / 0.54 / 0.50 | 0.55 / 0.58 / 0.51 | 0.58 / 0.56 / 0.58 |
| tracked hand (agentview) | 0.57 / 0.54 / 0.60 | 0.57 / 0.58 / 0.56 | 0.61 / 0.62 / 0.60 |
| tracked object (agentview; the moved one on contact rows) | 0.51 / 0.51 / 0.51 | 0.53 / 0.55 / 0.51 | 0.52 / 0.50 / 0.53 |
| spread between branches, imagined / real (agentview; wrist), mean abs px | 4.4 / 3.1; 22.8 / 27.6 | 3.9 / 3.1; 22.8 / 25.5 | 4.2 / 3.0; 24.1 / 28.3 |
| hand end point: imagined error / real move / tracker error on the real video (median px) | 15.8 / 15.3 / 1.2 | 18.2 / 17.5 / 1.4 | 19.5 / 23.1 / 0.9 |

**With the natural frame** (`--frame hand`): agentview 0.50 / 0.51 / 0.52 (training / held-out / LIBERO-PRO), wrist
0.46 / 0.47 / 0.50, sideview 0.56 / 0.55 / 0.53, tracked hand 0.52 / 0.54 / 0.56, tracked object 0.50 / 0.51 / 0.52.
Pairs: branches x 5 (1,680 / 720 / 840); 20 steps (the end of the first chunk) gives the same picture.

![Cosmos3-Edge imagination](../assets/cosmos/imagination.jpg)

*A training-task state (libero_object, holding the object): the expert's move, a random move and a turned move, each
real (upper row) and imagined (lower row) at 0, 20 and 40 steps; agentview left, wrist right. The imagined wrist view
moves with the camera as the real one does (the basket comes into view on the left for the expert's move), with
hallucinated detail (a yellow object for the random move); in the agentview the imagined arm barely moves.*

* **The imagined futures do depend on the actions** (imagined agentviews of different branches differ by about 4
  mean absolute pixels, the real ones by 3; same seed), unlike Flex-π's, but **in the third-person views not toward
  their own outcome**: agentview and sideview own-closer 0.50–0.58 on every split and every conversion tried, contact
  and free-space moves alike; the tracked hand 0.57–0.61 and the tracked object 0.51–0.53.
* **The wrist view follows the move once the frame is right** (0.74–0.75 on every split, held-out tasks and
  LIBERO-PRO's swapped scenes included; random and turned moves 0.78–0.84), as DROID's does in-domain. It is the
  camera's ego-motion that is imagined, not the consequences of contact: contact rows 0.68–0.74, and a move against
  the same move with the other grip 0.52 (the gripper is not imagined, as its inverse dynamics already suggested).
  The imagined hand in the agentview ends as far from its real end point as it started (15.8 px vs a 15.3 px real
  move, where the tracker follows the real hand to 1.2 px).
* **Calibration** (14 groups, 84 branches; agentview / wrist / sideview own-closer at 40 steps): natural frame
  0.54 / 0.45 / 0.53; DROID's flange convention (`link8`) 0.51 / 0.51 / 0.55; agentview-only canvas
  (`third_person_view`, 832 x 480) 0.54 / – / –; the other gripper convention 0.52 / 0.45 / 0.57; another seed
  0.52 / 0.47 / 0.55; no motion (control) 0.50; **fitted frame 0.57 / 0.78 / 0.57** (at 0.63 x scale, as inverse
  dynamics reads it: 0.57 / 0.73 / 0.54; at 1.4 x: 0.55 / 0.76 / 0.54; the other gripper convention, at 0.63 x:
  0.56 / 0.70 / 0.53). From the agentview alone, inverse dynamics hardly reads the arm's motion at all (predicted
  speed 0.06 x the true one, per-axis correlation 0.20–0.71, 1,475 moving frame pairs), though it reads the gripper
  there (0.94 for open, 0.28 for closed): the third-person views carry little of what the model knows about motion.

### Verdict and what would come next

**No-go for Cosmos3-Edge as the deployed WAM, at least zero-shot.** The go criterion asks for imagination faithful
to the action where the WAM's heads read the outcome (where the hand and the objects end up) and on contact moves.
Cosmos3-Edge imagines the commanded motion only as the wrist camera's ego-motion (0.74–0.75, below 0.8), not the arm
or the objects in the scene views, not the gripper, and contact moves are no better than free ones. Its own DROID
episode shows the same split, so this is the base model and not the LIBERO conversion. Phase 2 (a fine-tune, steering
its own policy, imagining its own steered execution) was not started.

* **A fine-tune would be teaching it a new embodiment**, including the third-person consequences of actions that it
  does not model even for DROID: the LIBERO slot is untrained, and the closest recipes are cosmos-framework's
  forward-dynamics post-training for DROID and its LIBERO policy fine-tunes (global batch 2,048 for 2,000–5,000
  iterations on 16 GPUs), far beyond a small fine-tune on two 4-GPU nodes, and Flex-π's small fine-tune (11,700
  samples) did not make it read its actions. The data side is cheap: 108 branch groups (648 branches, exact contact
  labels) take about 4 minutes on 8 CPU workers.
* **What carries over:** the branch groups and `cosmos_probe.py score` are model-agnostic (any WAM's imagined views
  against real counterfactual outcomes, with contact labels and hand / object readouts), and the inverse-dynamics fit
  (`cosmos_idcal.py`) is a general way to find how a pretrained action-conditioned video model reads a new
  embodiment's motion before trusting its forward dynamics.

```bash
# branch groups (LIBERO env; this repo on PYTHONPATH)
python scripts/cosmos_branches.py --repo <flex-pi> --libero-root <LIBERO-PRO> --hdf5-dir <hdf5> --split train \
    --tasks libero_spatial:0-6 libero_object:0-6 --demos 45-49 --groups 4 --seed 1 --out <groups>/train
# imagination and scores (a venv with torch 2.8, diffusers 0.43, transformers 5, lpips; one GPU per process)
python scripts/cosmos_probe.py imagine --groups '<groups>/train/*.npz' --layout droid --frame fit --out <imagined>
python scripts/cosmos_probe.py score --groups '<groups>/train/*.npz' --imagined <imagined> --out <imagined>/scores.json --track
# the in-domain control and the frame calibration
python scripts/cosmos_droid_check.py --root <DROID example> --out <dir>
python scripts/cosmos_idcal.py --groups '<groups rendered with --frame-every 1>/*.npz' --droid-root <DROID example> --out <dir>
```

## The server and the LIBERO env

`vlmrl/flexpi/server.py` runs in Flex-π's environment and serves the real simulator with Flex-π-executed moves over
HTTP; `vlmrl/envs/remote.py` is the generic client side (`RemoteVecEnv`, and `RemoteWAM` for any world-action model
served the same way, wrapped in `WorldModelVecEnv`). Messages are a JSON skeleton plus one `.npz` blob for the
arrays (frames travel as binary; nothing is pickled).

| route | request | reply |
|---|---|---|
| `/env/reset` | `start_states`: `{"suite", "task_id", "init": i}` (benchmark start) or `{..., "demo": k}` (hdf5 demonstration k) | `obs` |
| `/env/step` | `ids`, `actions` [n, 4]: (dx, dy, dz) cm in the image frame, grip | `results` (obs, reward = success, terminated, info) |
| `/env/expert` | `ids` | the move toward each slot's next demonstration waypoint (for `bc_steps`) |
| `/env/trace` | `ids` | the recorded steps of slots reset with `"record": true` (actions every step; frames, depth and state every 4th) |
| `/tasks` | `tasks` [(suite, id)] | instructions |
| `/wam/init`, `/wam/step` | (RemoteWAM's protocol) | served by `vlmrl.flexpi.wam` (the fine-tuned world model, one-step episodes from recorded states), not by the simulator server |

Every request carries a `session` and a `group`; a start state may also set `"controller"` (e.g. `straight`, for
cheap expert episodes). With `--reserve collect:6`, the last 6 workers serve only the `collect` group and requests are
served concurrently (Flex-π's forwards take turns), so a data collection can share the server with a trainer.

`env=libero` (`vlmrl/envs/libero.py`) is the trainer side: the VLM sees the agentview camera (upright, 256x256) and
replies `{"dx", "dy", "dz", "grip"}` in centimetres (+dx right in the image, +dy away from the camera, +dz up; at
most 15 cm). Tasks are `"suite:task_id"` names (no per-task code); training starts are demonstrations (whose
waypoints are the expert), evaluation starts the benchmark's (held-out tasks zero-shot).

## Running it

```bash
# in Flex-π's environment, this repo on PYTHONPATH
FP="--repo <flex-pi> --ckpt <ckpt>/checkpoints/weights/step_010860.pt --intrinsics <data>/libero_spatial_no_noops_lerobot/meta/camera_intrinsics.json"
python scripts/flexpi_steer_eval.py policy $FP --suite libero_spatial --tasks 0 --trials 5 --out policy.jsonl
python scripts/flexpi_steer_eval.py reach $FP --suites libero_spatial libero_goal --tasks 0 1 --out reach.jsonl
python scripts/flexpi_steer_eval.py waypoints $FP --hdf5-dir <hdf5> --suite libero_spatial --demos 2 --out wp.jsonl
python scripts/flexpi_steer_eval.py scripted $FP --libero-root <LIBERO-PRO> --hdf5-dir <hdf5> --suite libero_spatial_swap \
    --tasks 0 1 2 3 4 --trials 2 --methods straight project trust policy --out ood.jsonl
python scripts/flexpi_steer_eval.py summarize reach.jsonl wp.jsonl ood.jsonl
python scripts/flexpi_imagine_probe.py probe $FP --suites libero_spatial libero_goal --tasks 0 1 --states 2 --out probe.jsonl

# online RL: the server (GPU 0; 30 simulator workers rendering on both GPUs), vLLM and the trainer (GPU 1, this repo's
# environment)
python -m vlmrl.flexpi.server $FP --libero-root <LIBERO-PRO> --hdf5-dir <hdf5> --workers 30 --render-gpus 0,0,1 \
    --max-batch 12 --port 8765
GPU_UTIL=0.42 MAX_LEN=16384 scripts/launch_vllm.sh Qwen/Qwen3.5-4B 8011 1 --mm-processor-cache-gb 0
CUDA_VISIBLE_DEVICES=1 python scripts/train.py experiment=libero_flexpi out_dir=runs/libero_flexpi
python scripts/libero_eval_summary.py runs/libero_flexpi/metrics.jsonl          # per category + the plateau rule

# evaluation sets: LIBERO-PLUS (a server with --libero-root <LIBERO-plus>), and Flex-π's own policy as the reference
python scripts/libero_plus_tasks.py --plus <LIBERO-plus> --libero <LIBERO-PRO> --tasks libero_spatial:0-6 \
    libero_object:0-6 --per 8 --out plus_tasks.json             # eval in two halves: at most 2 tasks' envs per worker
python scripts/train.py experiment=libero_flexpi init_adapter=<clone> bc_steps=0 steps=0 eval_every=1 \
    eval_episodes=48 "env_kwargs.eval_tasks=[<48 of plus_tasks.json>]" out_dir=runs/eval_plus0
python scripts/libero_eval_summary.py runs/eval_plus0/metrics.jsonl --categories plus_tasks.json
python scripts/flexpi_policy_eval.py --url http://localhost:8765 --tasks libero_spatial:0-9 libero_object:0-9 \
    --episodes 192 --out runs/flexpi_policy/metrics.jsonl

# the world model: data (episodes, and counterfactual branches with a model-free server), fine-tune, probe
python scripts/flexpi_collect.py --url http://localhost:8765 --tasks libero_spatial:0-6 libero_object:0-6 \
    --episodes 600 --demos 45 --out <episodes>
python -m vlmrl.flexpi.server $FP --hdf5-dir <hdf5> --method straight --workers 30 --render-gpus 0,1 --port 8767 &
python scripts/flexpi_collect.py --url http://localhost:8767 --tasks libero_spatial:0-6 libero_object:0-6 \
    --episodes 4800 --branch 6 --demos 45 --out <branches>
torchrun --standalone --nproc-per-node 2 scripts/flexpi_wm_train.py $FP --data <episodes> <branches> \
    --out wm_lora.pt --accum 2 --p-branch 0.7
python scripts/flexpi_imagine_probe.py probe $FP --adapter wm_lora.pt --suites libero_spatial libero_object \
    --tasks 0 1 --states 2 --out probe_wm.jsonl

# one-step offline RL: start states, the value head (separate arm), the reward probe, the world model's server, RL
python scripts/flexpi_starts.py --repo <flex-pi> --libero-root <LIBERO-PRO> --hdf5-dir <hdf5> \
    --tasks libero_spatial:0-6 libero_object:0-6 --every 20 --out <starts>
python scripts/flexpi_value.py $FP --starts <starts> --episodes <episodes> --out value.pt
python scripts/flexpi_reward_probe.py pairs $FP --adapter wm_lora.pt --value value.pt --libero-root <LIBERO-PRO> \
    --starts <starts> --demos 45-49 --out runs/reward_probe
python scripts/flexpi_reward_probe.py judge --out runs/reward_probe --vllm_url http://localhost:8000 --judges ab,rlvlmf
python -m vlmrl.flexpi.wam $FP --adapter wm_lora.pt --starts <starts> --value value.pt --port 8780 &
python scripts/train.py experiment=libero_flexpi_wam env_kwargs.starts_dir=<starts> init_adapter=<clone> \
    reward=demo_patch eval_every=0 out_dir=runs/libero_flexpi_wam       # evaluate the checkpoints in the simulator after

# our turn-level WAM (straight-line executor): data, VAE, WAM, the go / no-go probe, one-step RL
python scripts/libero_wam_collect.py --libero-root <LIBERO-PRO> --hdf5-dir <hdf5> --out data/libero_wam/train \
    --tasks libero_90:0-89 libero_spatial:0-6 libero_object:0-6 libero_goal:0-9 libero_10:0-9 --episodes 250 --workers 60
python scripts/libero_wam_collect.py --meta --out data/libero_wam/tasks.json --tasks ...     # instruction, object, target
python scripts/wam_train.py vae data='data/libero_wam/train/*.npz' out=runs/libero_wam/vae.pt vae.image_size=256
python scripts/wam_train.py wam data='data/libero_wam/train/*.npz' vae=runs/libero_wam/vae.pt out=runs/libero_wam/wam \
    model.d_model=768 model.depth=12 model.heads=12 model.value_head=true max_delta=15
python scripts/libero_wam_probe.py --wam runs/libero_wam/wam/wam.pt --libero-root <LIBERO-PRO> --hdf5-dir <hdf5> \
    --set heldout --tasks libero_spatial:7-9 libero_object:7-9 --states 8 --out probe_heldout.json
python -m vlmrl.flexpi.server $SRV --method straight --workers 28 --render-gpus 0,0,0,1 --port 8765 &
python scripts/train.py experiment=libero_wam env_kwargs.wam_kwargs.checkpoint=runs/libero_wam/wam/wam.pt \
    env_kwargs.dataset_kwargs.paths='data/libero_wam/train/libero_spatial_*.npz,...' \
    env_kwargs.task_meta=data/libero_wam/tasks.json +env_kwargs.server_group=<run> init_adapter=<clone>

# the deployed WAM (native chunks): traces, VAE, WAM, steering evals (go / no-go #1), imagination probe (#2), RL
python scripts/libero_native_collect.py --source demos --libero-root <LIBERO-PRO> --hdf5-dir <hdf5> \
    --out data/libero_native/demos --tasks <training tasks> --demos 0-44 --workers 8 --gpus 0
python scripts/libero_native_collect.py --source flexpi --traces '<episodes>/*.npz,<branches>/*.npz' ... --gpus none
python scripts/libero_native_collect.py --source branch --branches 3 --branch-steps 48 ...      # world-model data
python scripts/libero_native_collect.py --source play --demos 0-19 ...                          # world-model data
python scripts/wam_train.py vae data='data/libero_native/demos/*.npz,data/libero_native/flexpi/*.npz' \
    out=runs/libero_native/vae.pt vae.image_size=128
python scripts/wam_train.py wam native=true data='data/libero_native/*/*.npz' vae=runs/libero_native/vae.pt \
    out=runs/libero_native/wam chunk=16 goal_horizon=4 model.d_model=768 model.depth=12 model.heads=12 \
    model.value_head=true steps=80000 cam_dropout=0.2 [latents_on_cpu=true max_gpu_gb=14]   # a shared GPU
python scripts/flexpi_steer_eval.py reach $FP --libero-root <LIBERO-PRO> --wam runs/libero_native/wam/wam.pt \
    --methods wam wam2d straight --suites libero_spatial libero_goal --tasks 0 1 2 3 4 5 6 --out reach.jsonl
python scripts/flexpi_steer_eval.py waypoints $FP --wam ... --hdf5-dir <hdf5> --demo-start 45 --demos 2 \
    --methods wam wam2d wampolicy straight --suite libero_spatial --tasks 0 1 2 3 4 5 6 7 8 9 --out wp.jsonl
python scripts/flexpi_steer_eval.py scripted $FP --wam ... --source demo --suite libero_spatial_swap ...
python scripts/libero_native_probe.py --wam runs/libero_native/wam/wam.pt --libero-root <LIBERO-PRO> \
    --hdf5-dir <hdf5> --set heldout --tasks libero_spatial:7-9 libero_object:7-9 --states 6 --out probe.json \
    [--method wamtrust --imagine trust]                    # the real executor and imagination, both trust-steered
# self-forcing fine-tune (the world mode on its own 2-5 chunk rollouts), then counterfactual moves the WAM executes
python scripts/wam_train.py wam native=true init=runs/libero_native/wam/wam.pt data='data/libero_native/*/*.npz' \
    out=runs/libero_native/sf steps=15000 lr=1.0e-4 warmup=500 latents_on_cpu=true moved_weight=4 moved_obj_weight=3 \
    p_rollout=0.25 rollout_chunks=5 rollout_steps=10 chunk=16 goal_horizon=4 cam_dropout=0.2
python scripts/libero_native_collect.py --source wammoves --wam runs/libero_native/sf/wam.pt --libero-root <LIBERO-PRO> \
    --hdf5-dir <hdf5> --out data/libero_native/wammoves --tasks <training tasks> --demos 0-44 --per-shard 23 \
    --wam-states 10 --workers 8 --gpus 0
python scripts/train.py experiment=libero_flexpi env_kwargs.reason=always env_kwargs.scene_notes=true \
    max_new_tokens=256 bc_steps=60 steps=0 out_dir=runs/clone_reason_always           # arm A's clone (B: when_needed)
python -m vlmrl.flexpi.server $SRV --method wam --wam runs/libero_native/wam/wam.pt --port 8766 &
python scripts/train.py experiment=libero_native_wam env_kwargs.wam_kwargs.checkpoint=runs/libero_native/wam/wam.pt \
    env_kwargs.dataset_kwargs.paths='data/libero_native/demos/*.npz' env_kwargs.task_meta=data/libero_wam/tasks.json \
    env_kwargs.url=http://localhost:8766 env_kwargs.reason=always init_adapter=runs/clone_reason_always/ckpt_bc
```

LIBERO-PRO: clone it and copy its Hugging Face `bddl_files` / `init_files` into `libero/libero/` (its README); pass the
clone as `--libero-root`.

## Cost

One RTX A6000, eager PyTorch in bf16 (no `torch.compile` or TensorRT; Flex-π reports 60 ms per action-only call on an
RTX 5090 with them), batch 1 unless noted, other jobs sharing the GPU:

| | |
|---|---|
| model load (built on the CPU, umT5 kept there) | about 2–3 min; 14 GB of GPU memory |
| one action chunk (input encoding + prefill + 4 denoising steps), `project` / `policy` | about 0.4 s |
| one `guide` chunk (4 gradient steps through the action expert per denoising step) | about 2.4 s |
| one move in the simulator (`project`: ~30 steps, 4–5 chunks; the simulator ~28 ms per step) | about 3 s (straight line: 0.8 s) |
| one task episode (10–13 moves) | 20–45 s (straight line: 4–6 s) |
| joint imagination of 32 steps (RGB, DINO, pointmap and actions, 4 steps, VAE decode) | 1.3 s; guided 11.4 s |
| server, 4 slots batched: 4 expert episodes (54 moves, 135 chunk calls) | 151 s |
| `bc_steps` smoke test (Qwen3.5-4B LoRA, HF rollouts): one BC step on 4 expert episodes | about 3 min of rollouts; 0.75 expert success, the clone's replies all valid |
| online RL step (48 episodes, 30 simulator workers, the update on the other GPU) | about 14 min; an eval of 96 episodes about 14 min; 90 steps in 21.8 h |
| evaluation, 192 episodes of the main set / 96 LIBERO-PLUS (in two halves) | about 38 / 16 min per policy |
| world-model data: 60 episodes / 120 counterfactual branches (straight line, no Flex-π) | about 12 min / 70 s |
| world-model fine-tune (LoRA rank 16, 61M parameters, 4 samples per step on two A6000s) | 3.3 s per step, 27 GB per GPU |
| start states (4,803, 4 processes) / value head (16k samples, DINOv3 features + MLP) | about 10 / 15 min |
| reward probe (84 states x 7 moves, simulator + imagination) | about 50 min |
| trust-steered counterfactual branches (24 simulator workers, Flex-π on one L40S) | about 1 min per 48 branches (2,400 in 55 min) |
| command-conditioned fine-tune (L40S, 1 sample per GPU forward, checkpointed blocks) | about 0.4 s per sample; 2,500 steps × 16 samples on 4 GPUs in 2.8 h |
| one imagined window with a command (8 denoising steps, decode) | 2–3 s; with classifier-free guidance 3–4 s |

## Open problems

1. **Imagination needs an action- or command-conditioned Flex-π, and no fine-tune got there.** After about 11,700
   samples (including counterfactual branches) its imagined futures still barely depend on the given chunk (1.1 vs
   12.3 mean absolute pixels between branches); command conditioning with a high-noise schedule works on training
   states only (*Flex-π as the world model of its own steered execution*). Next, if any: about 10× more
   counterfactual `trust` states and the same recipe, the test of whether it is data-limited.
2. **How much room to give Flex-π.** The hard projection fixes the hand path, so Flex-π cannot express what it is
   good at (where exactly to grasp, how to approach); without a constraint (`sdedit`) it overrides the command (as on
   Metaworld). The 3 cm trust region is one point in between and was not tuned; the radius trades command fidelity
   for skill and could also shrink as a move proceeds. Tasks that need a particular rotation or contact (libero_goal's
   drawers and stove) still fail with every command-following method.
3. **The displacement model is linear and rough** (median error 1.7 cm over 8 steps), so a move needs 4–5 re-steered
   chunks; a learned or per-state gain would cut the calls.
4. **The online RL ran on a faulty server** (garbled and noisy frames, dropped objects, the original instruction on
   the paraphrase suite; above): only its final evaluations are clean. A rerun on the fixed server would show what RL gets
   with correct observations throughout.
5. **Behaviour cloning's expert** is a demonstration's waypoints, so it exists only from the demonstrations' initial
   scenes (75% success through the text protocol in the smoke test); a retargeted demonstration
   (`expert_demo` start states) serves the benchmark's start states.
6. **Speed:** eager PyTorch; compiling the action-only path (Flex-π's `torch_compile` / TensorRT options) should give
   several times faster chunks.
