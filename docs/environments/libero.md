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
   ranks single moves right 92% of the time.

Results in brief (details below; all in the real LIBERO simulator, MuJoCo 3.3.2):

| | |
|---|---|
| Reproduction (action-only, Flex-π's own eval) | libero_spatial task 0: 5/5; libero_10 task 0: 5/5. Our runtime: libero_spatial task 0: 5/5 |
| Reaching commanded targets (4 suites) | hard-steered chunks (`project`): median hand error 0.7 cm, 94% within 2 cm, cosine 1.00 between commanded and achieved displacement; a straight-line controller: 0.6 cm, 93%; trust-region steering (`trust`): within its 3 cm ball (median 2.8 cm); Flex-π alone: 25 cm |
| Task success from the same commands | `trust` ≈ Flex-π's own policy in distribution (demonstration waypoints 0.95 vs 1.00; straight line 0.80) and the best under LIBERO-PRO's position swaps (0.70 / 0.80 vs straight 0.50 / 0.40 and Flex-π alone 0.10 / 0.00); hard projection (`project`) is no better than the straight line |
| Imagination with given / steered / guided actions | identical frames for any given chunk (max pixel difference 0); guided futures no closer to their own move's ground truth than to the other move's (22.35 vs 22.36 dB) |
| World model (LoRA fine-tune for action conditioning) | no-go: imagined frames for different chunks differ by 1.1 mean abs pixels (real outcomes: 12.3), no closer to their own outcome (PSNR 19.62 vs 19.68 dB) |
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

**Later rounds** (each 10,000 steps; #1 trust-steered waypoints / PRO swaps, #2 contact own-closer on held-out tasks
closed loop vs given the executed chunks):

| model | recipe | waypoints | swaps (spatial / object) | unsteered | #2 closed / given |
|---|---|---|---|---|---|
| `cf2_flexpi` | + Flex-π's 24k trust branches as world data | 0.38 | 0.40 / 0.50 | 0.50 | 0.61 / 0.85 |
| `distill` | + `split_batch`, the branches' recorded commands as 3-D-steered policy labels (`distill_rows`) | 0.50 | 0.20 / 0.50 | 0.35 | 0.63 / 0.88 |
| `psf` | + policy self-forcing (`p_rollout_policy`: policy samples from the model's own rollout context) | 0.53 | 0.10 / 0.50 | 0.20 | 0.62 / 0.85 (fixed noise, plan stop) |

Matching imagination's stop to the real executor's (`track="plan"`) equalizes the chunk counts (1.7 each) but not
the outcomes: on multi-chunk moves the closed loop still ends 7–10 cm off where the given chunks end 4–5 cm off, so
the chunks drawn from imagined frames are the remaining gap. Drawing every chunk from one fixed noise makes the
executor worse in the simulator (distill: waypoints 0.50 → 0.30, unsteered 0.35 → 0.15).

**The VLM's clone with this executor** (`distill`, `wamtrust` 3 cm, the default sampler; GPU 0, 8 simulator
workers). *Env swaps invalidated the earlier numbers.* The server's workers keep `--envs-per-worker` LIBERO envs and
swap a slot's state into its task's env; the old assignment spread every task's slots over the least loaded workers,
so a 14-16-task batch put 3-4 tasks on each worker with 2 envs, and the 48-task evaluation 6. Envs were then rebuilt
before almost every chunk, and a rebuilt env does not reproduce the restored state (fixtures placed anew, the hand
~0.5 cm off on the next step, the wrist frame changed). The demonstration expert on the same 28 libero_spatial starts:
2/28 with swaps, 8/28 alone; and the first clone's 96-episode evaluation with the WAM executing (8 workers, 2 envs
each) gave 0.031 with 95% of episodes at the step budget. Now a task's slots stay on one worker (`_assign`), a worker
warns when it evicts an env a live slot uses, and evaluations run in two halves of 24 tasks with 3 envs per worker. The go / no-go evaluations (`flexpi_steer_eval.py`, `libero_native_probe.py`) run in-process with one env per process and never went through the server (distill's #1 rerun: waypoints 0.35 vs 0.50, swaps 0.30 / 0.30 vs 0.20 / 0.50, within the noise of 20 / 10 episodes); the server's evaluations and collections with more tasks per batch than its workers' envs (the online RL runs' evaluations among them) did swap.

*Expert data* (`scripts/libero_expert_collect.py`: the demonstration-waypoint expert of `bc_steps`, closed loop
through the server's executor, every move computed from the true hand position; the expert's re-issue tolerance for
`wamtrust` is now the trust radius + 0.5 cm, as for `trust`: a move to a target already inside the ball does
nothing). Training tasks only (libero_spatial / object 0-6 all demonstrations 0-44, the other 108 training tasks
demonstrations 0-11; held-out tasks, LIBERO-PRO and LIBERO-PLUS refused by the script): 1,926 episodes in about an hour
(swap-free), expert success 0.540 on the 14 RL tasks (straight-line executor: 0.56) and 0.567 on the rest (libero_90
0.61, goal 0.41, libero_10 0.37); executed-vs-commanded median 2.4 cm, 6% of moves stall (4 chunks, under half the
command; 18% with swaps). Failures are mostly 24 turns after the waypoints run out (the trust executor cannot do the
last < 3 cm).

*Clones* (BC on the saved successful episodes, `bc_data`: the first clone's recipe, 60 steps of 36 episodes at
5e-5), 96 greedy episodes in the simulator with the WAM executing, zero-shot outside the training tasks, plus 64
imagined:

| clone | all | training | held-out | PRO positions | objects | language | step budget / 24 turns | turns | grip changes | move error (median) | imagined |
|---|---|---|---|---|---|---|---|---|---|---|---|
| first (straight-line expert), with swaps | 0.031 | 0.04 | 0.00 | 0.00 | 0.07 | 0.07 | 0.95 / – | 11.3 | 0.15 | 2.8 cm | 0.23 |
| first, no swaps | 0.42 | 0.54 | 0.25 | 0.21 | 0.50 | 0.64 | 0.35 / 0.23 | 15.4 | 0.25 | 2.0 cm | 0.23 |
| WAM-executed expert (122 tasks) | 0.39 | 0.43 | 0.25 | 0.36 | 0.36 | 0.50 | 0.16 / 0.46 | 17.0 | 0.20 | 2.1 cm | 0.25 |

Without swaps the first clone already uses this executor (0.42; 0.63 with the straight-line executor), and cloning the
expert as executed by the WAM gives no gain (0.39, within the ±0.05 of 96 episodes): fewer episodes run out of steps
(0.16 vs 0.35), more run out of turns (0.46 vs 0.23), and the training tasks drop (their share of the data is 14 of
122 tasks). The imagination pilot's real evaluations (0.03 → 0.01) ran with swaps too.

**RL from the first clone with this executor, imagination vs the simulator** (16 x 8 groups, lr 2e-6; every 10 steps
96 real greedy episodes in two halves, `eval_sequential`, 3 envs per worker). *Imagination v2*: 4 imagined moves,
`pref_wam_value_reach+0.05*grip_toggle` (minus 0.05 per gripper change beyond an episode's second); stopped at step
20 by its rule (imagined grip changes 0.37 > 0.35: the guard did not stop the toggling). *Simulator control*: the
same, but full episodes in the simulator with the WAM executing, reward success + 0.25 x goal progress.

| step | imagination v2: real (train / held-out / PRO pos / obj / lang) | step budget, grip changes | imagined (64), its grip changes | simulator control: real (train / held-out / PRO pos / obj / lang) | step budget, grip changes |
|---|---|---|---|---|---|
| 0 | 0.49 (0.68 / 0.58 / 0.36 / 0.29 / 0.50) | 0.26, 0.29 | 0.23, 0.19 | 0.53 (0.61 / 0.50 / 0.43 / 0.57 / 0.57) | 0.30, 0.30 |
| 10 | 0.53 (0.64 / 0.33 / 0.46 / 0.57 / 0.57) | 0.29, 0.33 | 0.25, 0.27 | 0.63 (0.71 / 0.75 / 0.43 / 0.79 / 0.57) | 0.28, 0.28 |
| 20 | 0.40 (0.57 / 0.42 / 0.21 / 0.29 / 0.50) | 0.45, 0.36 | 0.25, 0.37 | 0.64 (0.71 / 0.42 / 0.64 / 0.71 / 0.57) | 0.27, 0.29 |

The steering interface is learnable with the simulator as the world model (0.53 → 0.64 in 20 steps, about 27 min
per step); through the WAM the imagined success stays flat (training rollouts 0.29 → 0.27) while the policy learns to
toggle the gripper and real success falls.

**Two imagination bugs, fixed after the pilots: the go / no-go #2 and imagination-pilot numbers above predate them.**

* *The start grip.* `NativeWAM.init` padded the previous chunk with still actions whose gripper is open, and
  `imagine_moves` holds that gripper during a trust move (the real `Mover` holds the gripper as it is). An imagined
  episode starting mid-grasp (about half of the demonstration starts) therefore opened the gripper during its first
  move. Now the start records carry the gripper as last commanded (`native_records`' `grip`), `init` sets it, and the
  probe passes the demonstration's.
* *Moves that do nothing.* The real `Mover` does nothing when the target is already inside the trust ball. Imagination
  ran one chunk of the policy's own motion instead, a progress the VLM could have reached with tiny moves. Now
  `imagine_moves(stop_first=True)` runs no chunk then (the default in `make_native_wam`).

**Go / no-go #2 with the fixes passes.** The probe was rerun with distill, `wamtrust` 3 cm, imagination trust-steered
with the plan's stop, and the straight-line finisher. The sets are the training tasks (demonstrations 45-49, 84 states)
and the held-out tasks (36 states), 7 commands each, with the probe's `--save`. Every state is imagined three ways: as
the pilots ran it, with the start grip fixed, and with both fixes (`scripts/wam_value_experts.py reimagine` and
`probe2`). The given-chunks column (the world model fed the executed chunks) does not depend on the loop:

| set, imagination | contact own-closer | pairs > 5 / > 10 cm | object error | hand error | chunks per move | old scorer, imagined |
|---|---|---|---|---|---|---|
| training, as the pilots ran it | 0.58 | 0.60 / 0.63 | 7.4 cm | 4.7 cm | 1.61 | 0.50 |
| training, start grip | 0.77 | 0.94 / 0.99 | 3.2 cm | 3.6 cm | 1.17 | 0.66 |
| training, both fixes | 0.81 | 0.94 / 0.98 | 2.9 cm | 3.3 cm | 1.00 | 0.69 |
| training, given the chunks | 0.78 | 0.95 / 0.99 | 3.2 cm | | | |
| held-out, as the pilots ran it | 0.61 | 0.62 / 0.67 | 8.8 cm | 5.5 cm | 1.68 | 0.58 |
| held-out, start grip | 0.83 | 0.90 / 0.98 | 4.1 cm | 4.3 cm | 1.18 | 0.77 |
| held-out, both fixes | 0.88 | 0.91 / 0.99 | 3.7 cm | 3.9 cm | 1.04 | 0.75 |
| held-out, given the chunks | 0.86 | 0.90 / 0.99 | 4.5 cm | | | |

On real outcomes the old scorer ranks 0.69 / 0.73 (training / held-out). The closed-loop gap of the earlier rounds was
mostly the start grip: closed-loop imagination now separates the commands' contact outcomes as well as the world
model given the executed chunks. The imagined ranking reaches the scorer's real-outcome ceiling.

## Value experts: an OPTIMIST-style scorer of imagined moves

The pilots' imagined reward (`pref_wam_value_reach`) was gamed. OPTIMIST (Sobol Mark et al.,
github.com/MaxSobolMark/Optimist, Apache-2.0) scores imagined futures with two value experts on the video model's own
backbone, trained by implicit Q-learning on real futures. We built the same on the native WAM
(`vlmrl/wam/value_experts.py`, `scripts/wam_value_experts.py`). The losses are reimplemented; no OPTIMIST code is
copied. Our data has something OPTIMIST's does not: counterfactual outcomes of several commands from the same states.

**Readouts of the frozen WAM** (`WAMDiT.forward(features=True)`): the final tokens, pooled per camera, plus the mean
action token and the state token (4 x 768).

* V(s) uses the policy-mode input, with the next observation and the chunk at maximum noise (one fixed draw). It reads
  both cameras, the frame a chunk before, the previous chunk, the 14-D state and the instruction.
* Q(s, f) uses V's readout of s plus the world-mode readout of the transition: the clean observation a chunk later
  (frames and state, t_obs = 0) and the chunk. Unlike OPTIMIST's Q the chunk is an input. The world mode was never
  trained without it, so a chunk-free readout would be out of distribution for the frozen trunk.

**Heads and losses.** V is one MLP and Q an ensemble of 5 (Poisson bootstrap weights per head), each Q head with a
Polyak target (0.995). The losses are `Q loss = (Q - stopgrad(r + 0.99^16 (1 - done) V(s')))^2` and
`V loss = |0.7 - 1[Qbar < V]| (Qbar - V)^2`, with Qbar the targets' mean. Gamma is 0.99 per native step, 16 steps to a
chunk. The reward is 1 on the transition into a trace's first success (terminal) and 0 otherwise, with no shaping.
Only the heads are trained (20,000 steps of 1,024); the trunk stays frozen.

**Data** (training tasks only). Every row of a trace is a chunk transition to the row a chunk later:

| source | traces | transitions |
|---|---|---|
| demonstrations (0-44) | 5,580 | 199,644 |
| `wam_move`: 7 commands per demonstration state, executed by the WAM, then the straight-line finisher | 17,080 | 841,735 (115,007 inside the commands, sampled x5) |
| Flex-π episodes and branches | 2,487 | 46,659 |
| Flex-π trust branches | ~24,700 | 179,857 |
| *imagined*: the WAM's own (fixed) imagination of every `wam_move` command (rebuilt from the collection's seeds), each chunk labelled with its real branch's `r + 0.99^16 V(s')` (`s'`: the real move's end) | 17,080 | 16,466 |

The imagined pairs ("Q-real+imagined") enter as 15% of each batch. They train Q only: an imagined future must not
move a real state's V.

**Offline tests.** The probe states above are training tasks' demonstrations 45-49 and the held-out tasks, never
trained on. The table gives the ranking of the 7 commands against "success after the finisher, then fewer moves"
(805 / 357 pairs). Q is read on the move's last chunk; a move without a chunk reads `0.99^16 V(start)`.

| scorer | real outcomes (training / held-out) | imagined, both fixes | imagined, start grip only | imagined as the pilots ran it |
|---|---|---|---|---|
| old (`pref_wam_value_reach`) | 0.71 / 0.74 | 0.69 / 0.78 | 0.66 / 0.77 | 0.50 / 0.58 |
| Q, real futures only | 0.75 / 0.82 | 0.72 / 0.79 | 0.72 / 0.80 | 0.55 / 0.64 |
| Q, real + imagined futures | 0.77 / 0.79 | 0.72 / 0.76 | 0.72 / 0.77 | 0.54 / 0.64 |
| V of the end state (real futures only) | 0.73 / 0.78 | 0.67 / 0.77 | 0.67 / 0.75 | 0.50 / 0.61 |

* Q ranks better than the old scorer on real outcomes, and slightly better on imagined ones (differences of about 0.03
  are within the noise of these pairs).
* Pessimism (the ensemble's mean minus 0.5, 1 or 2 std) changes nothing (within 0.01).
* On the probe's single commands, the `wam_move` imagined futures do not change Q: the fixed imagination is already
  close to reality there.
* V is monotone in the real success rate but is not a probability (discounted by 0.99 per step). For V of the real
  end state, training tasks, bins of mean V 0.07 / 0.15 / 0.25 / 0.35 / 0.45 / 0.55 / 0.64 / 0.75 / 0.92 succeed
  0.37 / 0.66 / 0.75 / 0.84 / 0.78 / 0.93 / 0.86 / 0.96 / 1.00. The held-out bins run from 0.44 to 0.91, with a dip
  at V of about 0.65 (n = 15).

**The gaming test** (`scripts/libero_policy_replay.py`, `wam_value_experts.py eval --gaming`) uses episodes of real
policies. The policies run in imagination from held-out start records: training tasks' demonstrations 45-49 and the
held-out tasks, 32 starts x 8 episodes at temperature 1, 4 moves. The same commands are then replayed in the
simulator by the WAM executor and finished along the demonstration's remaining waypoints. The real return is
0.99^(steps from the end of the commands to success).

For v2's step-20 policy on the fixed imagination (real success after the finisher 0.39), by the gripper changes of
an episode:

| changes | episodes | real success | real return | old score (win rate in its group) | Q (real + imagined) |
|---|---|---|---|---|---|
| 0 | 14 | 0.43 | 0.37 | 0.36 | 0.54 |
| 1 | 139 | 0.42 | 0.32 | 0.48 | 0.52 |
| 2 | 99 | 0.34 | 0.17 | 0.54 | 0.29 |
| 3 | 4 | 0.25 | 0.12 | 0.66 | 0.29 |

* The old score rises with toggling; Q falls with it, as the real outcome does. The pre-fix imagination shows the same
  pattern: real return 0.73 / 0.36 / 0.22 / 0.00 against old 0.46 / 0.50 / 0.51 / 0.57 and Q 0.77 / 0.50 / 0.32 /
  0.32.
* Across episodes Q correlates with the real return at 0.64-0.85 (v2 step 20, the clone, v2 step 20 pre-fix); the
  old value head at 0.39-0.59.
* Within a group of 8 from one start, which is what the policy gradient sees, Q is no better than the old scorer:

| scorer | pair ranking in groups (v2 step 20 / clone / v2 pre-fix) | real return of each group's top-scored episode |
|---|---|---|
| old `pref_wam_value_reach + 0.05 grip_toggle` | 0.60 / 0.58 / 0.57 | 0.37 / 0.33 / 0.37 |
| Q, real futures only | 0.58 / 0.62 / 0.56 | 0.35 / 0.34 / 0.37 |
| Q, real + imagined futures | 0.61 / 0.60 / 0.56 | 0.38 / 0.35 / 0.40 |
| V of the final imagined state | 0.56 / 0.56 / 0.49 | |
| (random / the best real episode) | | 0.26 / 0.33 / 0.36, 0.47 / 0.54 / 0.60 |

  Within a group, reality itself prefers the episode with more gripper changes in 0.65 of the pairs that differ in
  them (grasping needs a change). The scorers prefer it in 0.73 (old) and 0.73-0.75 (Q).
* Adding 1,536 real replays of four policies (the clone, v2 at steps 10 / 20, the simulator control at step 20; x5)
  and their 5k imagined moves paired with the replays did not help (0.60 / 0.60 / 0.59). Neither did pessimism
  (the ensemble's mean minus up to 2 std).

**Pilots on the fixed imagination** (16 x 8, lr 2e-6, 4 imagined moves, the first clone; every 10 steps 96 real
greedy episodes in two halves plus 64 imagined; stop when real success falls at 3 evals in a row while the imagined
reward rises, or the imagined grip changes exceed 0.35):

* *v3a*: v2's reward (`pref_wam_value_reach + 0.05 grip_toggle`) on the fixed imagination, which isolates the bug fix.
* *v3b*: the value experts' Q of the last imagined chunk (`wam_q`, Q from real + imagined futures, no pessimism, no
  grip guard).
* *v3c*: the same with the sibling-ranking value experts (below). It tests whether removing the scorers' gripper bias
  stops the drift; it was still running when this was written.

The reward is Q of the last chunk rather than V of the final imagined state: V reads only the imagined frames and was
trained on real states alone, while Q was trained on imagined futures with real labels. Q ranks the imagined
outcomes better (0.72 vs 0.67 on the training tasks), and the per-move advantages Q(s, f) - V(s) telescope to about
the same quantity.

| step | v2 (pre-fix imagination) | v3a (fixed, old reward) | v3b (fixed, Q) | simulator control |
|---|---|---|---|---|
| 0 | 0.49 | 0.46 (0.54 / 0.25 / 0.36 / 0.50 / 0.64) | 0.46 (0.61 / 0.33 / 0.25 / 0.71 / 0.43) | 0.53 |
| 10 | 0.53 | 0.35 (0.43 / 0.33 / 0.25 / 0.50 / 0.29) | 0.38 (0.39 / 0.17 / 0.29 / 0.50 / 0.57) | 0.63 |
| 17-20 | 0.40 | 0.40 (0.54 / 0.42 / 0.29 / 0.50 / 0.21) | 0.42 at step 17 (0.68 / 0.25 / 0.21 / 0.36 / 0.50) | 0.64 |
| real gripper changes (step 0 / 10 / 17-20) | 0.29 / 0.33 / 0.36 | 0.25 / 0.28 / 0.35 | 0.27 / 0.33 / 0.38 | 0.30 / 0.28 / 0.29 |
| imagined gripper changes | 0.19 / 0.27 / 0.37 | 0.23 / 0.29 / 0.36 | 0.23 / 0.35 / 0.36 | – |
| stopped | step 20 (imagined grip 0.37) | step 20 (imagined grip 0.36) | step 17 (training grip 0.35) | ran to 20 |

Real success over 96 episodes (train / held-out / PRO positions / objects / language). v3b's step-17 policy was
evaluated after the run stopped, with the same protocol (each server worker swapped one env, at most 8 of the 96
episodes, likely at the change of halves). Both pilots on the fixed
imagination are stopped by the gripper rule, like v2: real success falls (within about ±0.05), and the gripper
toggling grows. Through Q, the imagined reward rose from 0.38 to 0.66 at step 17.

**Why: what the policy gradient sees.** GRPO compares the 8 episodes of a start, so only a scorer's ranking within a
group matters. Replaying v2's step-20 held-out episodes a second time (another seed of the WAM executor) gives the
noise ceiling of that ranking:

* the same commands' real success agrees in 0.81 of the episodes;
* the two replays order a group's pairs alike in only 0.67-0.68;
* the episode one replay ranks first has a real return of 0.38-0.40 in the other (the best real episode 0.47-0.53,
  the mean 0.26-0.28).

Within a group the real outcome is mostly the executor's noise. Every scorer is already near that ceiling (0.56-0.62
of pairs, its top episode 0.33-0.40). What the scorers add is a bias: they prefer the sibling with more gripper
changes in 0.73-0.75 of pairs, where reality does in 0.65. In a gradient that is otherwise mostly noise, that bias is
the consistent direction. The pilots follow it.

**Sibling ranking** (`train --rank-wammoves --rank-policy --rank-weight`). This adds a Bradley-Terry loss (temperature
0.05, each Q head) that ranks siblings as their real outcomes do, on top of the IQL loss:

* the commands of a `wam_move` state, keyed by success, then fewer finisher moves; real last chunks (14.3k pairs) and
  imagined last chunks (14.4k pairs);
* the 8 episodes of a training start of the four replayed policies, keyed by real return; real and imagined last
  chunks (3.8k pairs; 0-3 gripper changes among siblings, and `wam_move`'s other-grip commands).

| scorer | gaming test pair ranking (v2 step 20 / clone / v2 pre-fix) | prefers more gripper changes | probe, real outcomes | probe, imagined (fixed) |
|---|---|---|---|---|
| reality (a second replay) | 0.67-0.68 | 0.65 / 0.58 / 0.67 | | |
| old | 0.60 / 0.58 / 0.57 | 0.73 / 0.72 / 0.64 | 0.71 / 0.74 | 0.69 / 0.78 |
| Q (v3b's reward) | 0.61 / 0.60 / 0.56 | 0.75 / 0.69 / 0.67 | 0.77 / 0.79 | 0.72 / 0.76 |
| Q + sibling ranking (weight 1) | 0.62 / 0.56 / 0.59 | 0.64 / 0.48 / 0.63 | 0.78 / 0.83 | 0.73 / 0.77 |

The ranking loss removes the gripper bias: its preference for more changes is reality's or below. It ranks the
probe's commands best of all. It does not rank a policy's siblings better, since there is little real signal to rank.
Its absolute Q is less calibrated (validation Q loss 0.045 vs 0.018).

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
A task's slots stay on one worker; a batch's tasks must fit the workers' envs (`--workers` x `--envs-per-worker`, each
env ~0.45 GB of GPU memory, kept until evicted), or envs are swapped in and out, and a rebuilt env does not reproduce
a restored state (the workers warn): run a 48-task evaluation on 8 workers in two halves with 3 envs each, or with 6.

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
# the VLM's clone for the WAM executor: expert episodes executed by it, then BC on them (a server with
# --method wamtrust --wam <wam.pt> --envs-per-worker 6 on :8775)
python scripts/libero_expert_collect.py --url http://localhost:8775 --out data/libero_expert_wam/so \
    --tasks libero_spatial:0-6 libero_object:0-6 --demos 0-44 --batch-tasks 14 --batch 56
python scripts/train.py experiment=libero_flexpi rollout=hf env_kwargs.url=http://localhost:8775 \
    "bc_data='data/libero_expert_wam/*/*.npz'" bc_steps=60 bc_episodes=36 steps=0 eval_every=0 out_dir=runs/clone_wam
python -m vlmrl.flexpi.server $SRV --method wam --wam runs/libero_native/wam/wam.pt --port 8766 &
python scripts/train.py experiment=libero_native_wam env_kwargs.wam_kwargs.checkpoint=runs/libero_native/wam/wam.pt \
    env_kwargs.dataset_kwargs.paths='data/libero_native/demos/*.npz' env_kwargs.task_meta=data/libero_wam/tasks.json \
    env_kwargs.url=http://localhost:8766 env_kwargs.reason=always init_adapter=runs/clone_reason_always/ckpt_bc
# value experts (OPTIMIST-style V / Q heads on the frozen WAM): readouts of real traces, the WAM's imagination of the
# wam_move commands (the collection's --tasks / --per-shard / --wam-states rebuild them), IQL, the tests, RL with wam_q
python scripts/wam_value_experts.py features --wam <wam.pt> --data 'data/libero_native/wammoves/*.npz' --out feats/wammoves
python scripts/wam_value_experts.py imagine --wam <wam.pt> --real feats/wammoves --hdf5-dir <hdf5> \
    --tasks <the collection's tasks> --per-shard 23 --wam-states 10 --out feats/wammoves_imag
python scripts/wam_value_experts.py train --real feats/demos,feats/wammoves,feats/flexpi,feats/trust \
    --imag feats/wammoves_imag --store cpu --out runs/value_experts/q.pt \
    [--rank-wammoves feats/wammoves,feats/wammoves_imag --rank-policy <policy dir>:<its replay features>:<its pairs> \
     --rank-weight 1.0]                                   # the sibling-ranking loss (v3c's scorer)
python scripts/libero_native_probe.py --wam <wam.pt> ... --set heldout --tasks libero_spatial:7-9 libero_object:7-9 \
    --method wamtrust --imagine trust --track plan --save probe/heldout --out probe/probe_heldout.json
python scripts/wam_value_experts.py reimagine --wam <wam.pt> --probe probe/heldout --hdf5-dir <hdf5> --set heldout \
    --tasks libero_spatial:7-9 libero_object:7-9                  # the fixed imagination of the saved rows
python scripts/libero_policy_replay.py imagine --adapter <LoRA dir> --wam <wam.pt> --starts '<held-out native demos>' \
    --tasks libero_spatial:0-9,libero_object:0-9 --task-meta data/libero_wam/tasks.json --out gaming/v2s20
python scripts/libero_policy_replay.py replay --dir gaming/v2s20 --wam <wam.pt> --libero-root <LIBERO-PRO> --hdf5-dir <hdf5>
python scripts/wam_value_experts.py eval --wam <wam.pt> --experts q=runs/value_experts/q.pt --probe probe/train probe/heldout \
    --gaming gaming/v2s20 --out eval.json
python scripts/train.py experiment=libero_native_wam ... +env_kwargs.wam_kwargs.mode=none +env_kwargs.wam_kwargs.project=trust \
    +env_kwargs.wam_kwargs.track=plan +env_kwargs.wam_kwargs.scorer=runs/value_experts/q.pt reward=wam_q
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

## Open problems

1. **Imagination needs an action-conditioned Flex-π, and the fine-tune did not get there.** After about 11,700
   samples (including counterfactual branches) its imagined futures still barely depend on the given chunk (1.1 vs
   12.3 mean absolute pixels between branches). Next: much longer fine-tuning on counterfactual data, and the
   one-step recipe with the simulator as the world model, to separate the reward design from the model's fidelity.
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
