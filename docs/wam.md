# A small world-action model for Metaworld

`vlmrl/wam/` is a small **world-action model (WAM)** for turn-level Metaworld: one network that is both a **policy**
(it predicts the next move) and a **learned simulator** (it predicts the next frame, state and success given a move).
It works in exactly the env's spaces (`MetaWorldVecEnv(action_frame="camera")`), so it can stand in for the simulator
behind `WorldModelVecEnv` (see [World-action models](environments/world-models.md)).

## Results

One model per benchmark (MT10, ML10, ML45), 40M parameters (+ a 2.7M VAE), the same recipe for each (no per-task
code). Closed loop in
the real simulator (`MetaWorldVecEnv(action_frame="camera")`, 15 moves, the WAM's policy mode with 20 DDIM steps),
50 episodes per task on the benchmark's own variations at seed 0 (`wam/eval.py::closed_loop`), next to the scripted
expert on the same episodes:

| | scripted expert | **WAM policy** | WAM + goal offset (ablation) | best VLM clone (for reference) |
|---|---|---|---|---|
| MT10 (10 tasks; variations not in training) | 0.92 | **0.91** | – | – |
| ML10, 10 training tasks | 0.89 | **0.86** | 0.85 | 0.89 cloned / 0.99 after RL |
| ML10, 5 held-out tasks | 0.74 | **0.15** | 0.34 | 0.34 cloned / 0.38 after RL |
| ML45, 45 training tasks (10 episodes each) | 0.80 | **0.75** | – | 0.78 cloned / 0.86 after RL |
| ML45, 5 held-out tasks | 0.92 | **0.44** | – | 0.30 cloned / 0.41 after RL |

The WAM gets the task's object offset (the ML benchmarks' observation has it) and finds the goal in the image. The VLM
clones (Qwen3.5-4B LoRA, this repo's best recipe) are told the object offset every turn *and* the goal offset at the
start, and their training-task numbers are on the training variations themselves; the WAM's are on variations it never
saw. The ablation adds the goal offset to the WAM's state (`goal=True`, dead-reckoned from the start offset as the
VLM's `goal_text` gives it): it doubles ML10 held-out success, all from drawer-open (0.00 → 0.80: moving the hand to
the goal opens the drawer), the same effect the VLM clones show on door-close.

On the training tasks the policy is within 0.01–0.05 of the scripted expert it clones, above it on peg-insert-side
(MT10 0.84 vs 0.74) and below on push (0.76 vs 0.82). It transfers to held-out tasks that reuse a demonstrated motion
(ML10 sweep-into 0.72; ML45 door-lock 0.80, door-unlock 0.82, hand-insert 0.56) and not to the others.

### Per task (closed loop, 50 episodes per task)

| MT10 | expert | WAM |
|---|---|---|
| button-press-topdown | 1.00 | 1.00 |
| door-open | 0.60 | 0.62 |
| drawer-close | 1.00 | 1.00 |
| drawer-open | 1.00 | 1.00 |
| peg-insert-side | 0.74 | 0.84 |
| pick-place | 1.00 | 0.98 |
| push | 0.82 | 0.76 |
| reach | 1.00 | 0.94 |
| window-close | 1.00 | 1.00 |
| window-open | 1.00 | 1.00 |
| **mean** | **0.92** | **0.91** |

| ML10 training tasks | expert | WAM | + goal |
|---|---|---|---|
| basketball | 0.80 | 0.74 | 0.74 |
| button-press-topdown | 1.00 | 1.00 | 1.00 |
| door-open | 0.60 | 0.50 | 0.58 |
| drawer-close | 1.00 | 1.00 | 1.00 |
| peg-insert-side | 0.66 | 0.70 | 0.66 |
| pick-place | 1.00 | 0.96 | 1.00 |
| push | 0.82 | 0.78 | 0.64 |
| reach | 1.00 | 0.94 | 1.00 |
| sweep | 1.00 | 1.00 | 0.92 |
| window-open | 1.00 | 1.00 | 1.00 |
| **mean** | **0.89** | **0.86** | **0.85** |

| held-out tasks | expert | WAM | + goal |
|---|---|---|---|
| ML10 door-close | 1.00 | 0.02 | 0.00 |
| ML10 drawer-open | 1.00 | 0.00 | 0.80 |
| ML10 lever-pull | 0.16 | 0.00 | 0.00 |
| ML10 shelf-place | 0.78 | 0.00 | 0.00 |
| ML10 sweep-into | 0.76 | 0.72 | 0.88 |
| **ML10 mean** | **0.74** | **0.15** | **0.34** |
| ML45 bin-picking | 0.82 | 0.00 | |
| ML45 box-close | 0.90 | 0.00 | |
| ML45 door-lock | 1.00 | 0.80 | |
| ML45 door-unlock | 1.00 | 0.82 | |
| ML45 hand-insert | 0.88 | 0.56 | |
| **ML45 mean** | **0.92** | **0.44** | |

ML45's training tasks (10 episodes each): 0.75 against the expert's 0.80; the WAM matches or beats the expert on 31 of 45,
lowest relative to it on coffee-pull (0.40 vs 0.90), assembly (0.60 vs 1.00), pick-out-of-hole and pick-place-wall
(0.70 vs 1.00). An earlier ML10 model whose VAE had also seen frames of the held-out drawer-open (trained on all 12
collected classes, 40k steps) scored 0.87 / 0.18: the clean model above loses nothing on the training tasks.

### As a world model

Open loop from real observations at t0 (the recorded history), driven by the true executed moves (expert + noise and
random moves), feeding back its own frames and states (`wam/eval.py::frame_prediction`, 4000 windows of the held-out
episodes; pixels in [0, 1] at 224×224; PSNR averaged over frames). *copy* repeats the frame at t0; *VAE* is the
reconstruction of the true frame, the ceiling.

| episodes | PSNR h=1 / 3 / 5 (dB) | copy | VAE | hand error (cm) h=1 / 3 / 5 | object error (cm) h=1 / 3 / 5 |
|---|---|---|---|---|---|
| MT10, variations not in training | 26.1 / 24.5 / 23.5 | 20.3 / 18.9 / 18.5 | 32.4 | 1.1 / 2.0 / 2.8 | 1.4 / 3.0 / 4.4 |
| ML10 training tasks, new variations | 26.5 / 24.8 / 23.8 | 20.1 / 18.7 / 18.2 | 32.6 | 1.0 / 1.9 / 2.7 | 1.5 / 3.5 / 5.7 |
| ML10 held-out tasks | 22.3 / 20.8 / 20.0 | 19.7 / 18.2 / 17.8 | 28.6 | 2.2 / 4.0 / 5.3 | 4.0 / 8.0 / 10.9 |
| ML45 held-out tasks | 22.9 / 21.5 / 20.5 | 19.8 / 18.9 / 18.6 | 28.1 | 1.4 / 2.6 / 3.6 | 2.2 / 4.3 / 6.0 |
| ML10 training tasks, 45-class WAM (below) | 25.2 / 23.7 / 22.9 | 20.3 / 19.0 / 18.4 | 31.8 | 1.3 / 2.4 / 3.2 | 1.7 / 3.8 / 6.1 |
| ML10 held-out tasks, 45-class WAM | 22.8 / 21.2 / 20.5 | 19.9 / 18.4 / 18.0 | 30.3 | 2.0 / 3.9 / 5.2 | 3.5 / 6.8 / 8.9 |

MSE at h = 1 / 3 / 5: 0.0029 / 0.0041 / 0.0052 (MT10), 0.0026 / 0.0039 / 0.0050 (ML10 training tasks), 0.0066 /
0.0093 / 0.0108 (ML10 held-out), 0.0063 / 0.0085 / 0.0105 (ML45 held-out). With 5 DDIM steps instead of 20 the MT10
policy still scores 0.91 and one-step PSNR is 26.6 dB (fewer steps give smoother frames, which MSE rewards).

**Success head** (h = 1, threshold 0.5): on training tasks accuracy 0.97–0.98, balanced accuracy 0.86–0.89, precision
0.85, recall 0.73–0.80; on held-out tasks accuracy 0.94–0.95 but recall 0.17–0.21 (balanced 0.57–0.60).

Real (top) vs imagined (bottom) whole episodes, imagined from the first frame with the episode's true moves:

![MT10, new variations](assets/wam/strip_mt10.png)
![ML10 training tasks, new variations](assets/wam/strip_ml10_train.png)
![ML10 held-out tasks](assets/wam/strip_ml10_heldout.png)
![ML45 held-out tasks](assets/wam/strip_ml45_heldout.png)

On training tasks the imagined episode follows the arm and the objects (the drawer closing, the peg entering the hole)
over 9 moves, with blurred textures; on held-out tasks the arm is followed but objects the model never saw (lever, box
lid, lock) smear within a few moves.

## Design: what comes from Cosmo, what changed

The design follows [Cosmo](https://github.com/Mandred009/Cosmo_Small_WAM) (a ~52M latent-diffusion WAM for LIBERO and
an SO-101 arm), kept small:

| | Cosmo | here | why |
|---|---|---|---|
| frames | conv VAE, 256² → 64×16×16 | conv VAE, 224² → 8×28×28 (`wam/model.py::VAE`) | the env's 224 crop; 8× downsampling keeps the gripper fingers and goal markers (a few pixels) |
| backbone | DiT, adaLN-Zero, 10 blocks × 512 | same, 8 blocks × 512, fused attention (`wam/model.py::WAMDiT`) | |
| outputs | next 8 frames, 8 states, 8 actions | next frame, next state, **one move**, success logit | the VLM sends one move per turn and the WAM must answer it; a move is a 10 cm waypoint, not a 20 Hz command |
| objective | v-prediction; separate obs / action timesteps; world / policy / joint samples | same, world and policy samples only (50/50) | the policy learns the expert's clean move (DART labels), the world model the executed noisy move; joint samples would mix the two |
| history | 8 frames, 7 past actions; noise + dropout augmentation, the level told to the model | 2 frames + the current one uncompressed, 1 past move; same augmentation (the current frame never dropped) | moves end with the hand at rest: the state is nearly Markov |
| state | end-effector pose | hand xyz (cm), gripper opening, **object offset** (cm) | the ML benchmarks' observation has the object (they hide only the goal); the VLM prompt (`object_text`) shows it, so the WAM must predict it |
| task | frozen Qwen2.5-0.5B instruction embedding | frozen MiniLM-L12 embedding of `metaworld.task_text`, stored in the checkpoint (`text.py`) | the VLM's own instruction; a held-out task gets its own (untrained) embedding instead of an unknown id |
| success | – | logit on the state token, BCE on world samples | episode termination in imagined rollouts (`extras["success_prob"]`, `done`) |

## Data

`scripts/wam_collect.py` drives Metaworld's scripted experts (`metaworld.py::oracle_action`) through
`MetaWorldVecEnv(action_frame="camera")`, 15 moves per episode, and records every observation, the executed move and
the expert's move (`wam/data.py::collect_episodes`). The noise mix (`wam/data.py::NoiseMix`), drawn per episode:

* 35 %: the expert + Gaussian noise of std U(0, 1) cm on dx/dy/dz (DART);
* 35 %: + std U(1, 3) cm;
* 30 % exploratory: + std U(0, 2) cm, and each turn with probability U(0.2, 0.6) a **random move** instead (uniform
  direction, length U(0, 10) cm; the expert's grip half the time, else open / keep / close), so the world model also
  sees the moves a VLM makes.

The policy is trained on the expert's moves in the first two kinds of episodes (`policy_labels=dart`); the world model on
every transition. Resets are deterministic per task variation (the reset seed does nothing), so diversity comes from the
variations: the training pool uses `ML1:<task>` variations (train + test, 100 per benchmark seed) of seeds ≥ 1000.
Evaluation uses the benchmarks' own variations at seed 0 (MT10's 50 per task, ML10's training and held-out tasks,
ML45's held-out tasks); training variations within 0.5 mm of one are dropped. A larger margin is not possible for the
tasks whose variations are one coordinate over ~20 cm (drawer-*, window-*, button-press-topdown, door-open, sweep): the
100–150 evaluation variations cover that range densely (median distance to the nearest one 0.3–0.8 mm), so their
held-out variations are interpolations. For reach / push / pick-place / peg-insert-side / basketball (2–6 coordinates)
the nearest training variation is typically 2.5–4.6 cm away.

The pool holds every MT10 and ML10 class (ML45's training classes contain both); a model trains on a subset
(`tasks=MT10`, `tasks=ML10`). Training on ML10's classes from extra seeds is outside the ML10 protocol in the sense
of `train_seeds > 1` (more positions of the same training tasks), not in what the held-out tasks are. The ML10
model's VAE is trained on ML10's training classes only (`VAETrainConfig.tasks`), so no held-out task's frames are seen.

| pool | tasks | episodes | observations | size | collection (64 cores, 48 workers) |
|---|---|---|---|---|---|
| `train` | MT10 ∪ ML10 training (12) | 12 × 1200 | 163k | 6.7 GB | 4 min |
| `train45` | ML45 training (45) | 45 × 300 | 160k | 6.9 GB | 4 min |
| `eval` | MT10, ML10 train / test, ML45 test (seed 0) | 1 per variation: 1500 | 15k | 0.7 GB | 2 min |

Scripted-expert success inside the pool (σ < 1 cm episodes / σ 1–3 cm / exploratory): reach 1.00 / 1.00 / 0.99,
pick-place 0.91 / 0.35 / 0.34, push 0.74 / 0.32 / 0.29, peg-insert-side 0.73 / 0.43 / 0.13, basketball 0.58 / 0.20 /
0.08, door-open 0.60 / 0.57 / 0.22, the drawer / window / button tasks 1.00 / 0.94–1.00 / 0.49–0.86.

### On-disk format

One `.npz` shard per (task, seed): step arrays with one row per observation (`image` 224×224×3 uint8, `state`,
`object_offset`, `goal_offset`, `moved`, `action` (executed; NaN on the last row), `expert_action`, `random`, `success`,
`path`, `progress`, `episode`, `t`) and per-episode arrays (`ep_env_name`, `ep_benchmark`, `ep_split`, `ep_bench_seed`,
`ep_task`, `ep_seed`, `ep_noise`, `ep_random_p`, `ep_end`, `ep_rand_vec`), plus `frame` (the camera rotation). The full
table is the docstring of `vlmrl/wam/data.py`. Load with `wam/data.py::load_episodes`; `EpisodeData.start_states(rows)`
turns any rows into start states for the WAM (recorded image, state, offsets, the expert's move as the reference action)
that also reset the simulator (`benchmark`, `split`, `task`, `bench_seed`).

## Interface

`wam/adapter.py::MetaWorldWAM` implements the `WorldActionModel` protocol, and `wam/adapter.py::make_wam` is the
factory for [VLM-RL through a WAM](training/wam_rl.md) (`env=metaworld_wam`; the checkpoint and dataset paths may be
`s3://` URIs, fetched once). Which reward to use with it, and how well each ranks the rollouts it imagines (the
recommended `pref_wam_obj`: 0.92; a 4B VLM judge on its frames: 0.55), is on that page:

```yaml
env: metaworld_wam
env_kwargs: {benchmark: ML10, start: live, prompt_style: compact_rel, action_frame: camera, object_text: true,
             goal_text: true, wam: "vlmrl.wam.adapter:make_wam",
             wam_kwargs: {checkpoint: runs/wam/ml10/wam.pt, sample_steps: 20, policy_steps: 10}}
reward: pref_wam_obj          # or action_align (reference: the WAM's action head), pref_vlm_judge
eval_sets: {train_tasks: {eval_split: train, role: eval}, heldout_tasks: {eval_split: test, role: eval}}
```

Offline starts from recorded frames: `start: offline, dataset_loader: "vlmrl.wam.data:offline_records",
dataset_kwargs: {paths: "data/wam/eval/ML10_train_*.npz"}` (or the training pool with `tasks: ML10`; `rows: first` for
episode starts only). `make_wam` rejects a Metaworld config the checkpoint was not trained for (another action frame,
camera, crop or image size). Directly:

```python
from vlmrl.envs.metaworld_wam import OBS_KEYS
from vlmrl.envs.world_model import WorldModelVecEnv
from vlmrl.wam.adapter import MetaWorldWAM, start_states_from_env
from vlmrl.wam.data import load_episodes

wam = MetaWorldWAM("runs/wam/ml10/wam.pt")                  # device="cuda", sample_steps=20
env = WorldModelVecEnv(wam, carry_keys=("env_name",), extra_keys=OBS_KEYS)
data = load_episodes(paths)
obs = env.reset(data.start_states(rows))                     # offline: recorded frames
obs = env.reset(start_states_from_env(real_env, starts))     # online: live resets of the real env (one frame)
ref = wam.predict_action(env._states)                        # (N, 4): the WAM policy's move at these states
```

* `init(start_states)`: a start state needs `image` (224 crop), `state` (hand xyz cm + gripper opening), `env_name` or
  `instruction`, and `object_offset`; `goal_offset` is optional (dead-reckoned from the hand's motion afterwards). One
  frame is enough: the history is padded with it, as in training.
* `step(states, actions)` → next states, 224×224 frames, extras `success_prob` (the success head), `success`
  (`success_prob >= 0.5`, a bool, since `WorldModelVecEnv` reads it with `bool()`), `done` (the probability,
  thresholded by `WorldModelVecEnv(done_threshold=0.5)`), `state`,
  `object_offset`, `goal_offset`, `moved` — what `MetaWorldTextInterface` reads (`compact_rel` with `object_text` /
  `goal_text` works unchanged). Moves are the env's: (dx, dy, dz) cm in the camera frame, grip < 0 close, > 0 open,
  0 keep, xyz shortened to 10 cm.
* `predict_action(states)`: the policy's move, (N, 4), same space (grip ±1).
* `observe(states, actions, observations)`: advance with real observations instead (closed-loop control).
* Fine-tuning on new real transitions: `wam/data.py::episode_from_trajectory` (a `Trajectory` from the real env) +
  `wam/data.py::save_episodes`, then `wam/train.py::finetune` (keeps the VAE, normalization and instruction table).

## Running it

```bash
# data (headless EGL; 48 workers on a 64-core machine)
python scripts/wam_collect.py train --out data/wam/train --tasks MT10,ML10 --episodes 1200 --workers 48
python scripts/wam_collect.py train --out data/wam/train45 --tasks ML45 --episodes 300 --workers 32
python scripts/wam_collect.py eval --out data/wam/eval --workers 30
# one VAE per model, on its training classes only (MT10's may see all 12 collected classes: MT10 has no held-out tasks)
python scripts/wam_train.py vae data='data/wam/train/*.npz' out=runs/wam/vae.pt
python scripts/wam_train.py vae data='data/wam/train/*.npz' tasks=ML10 out=runs/wam/vae_ml10.pt
python scripts/wam_train.py vae data='data/wam/train45/*.npz' tasks=ML45 out=runs/wam/vae_ml45.pt
# the WAMs (data= may list globs; the latent cache is written next to the shards on first use)
python scripts/wam_train.py wam data='data/wam/train/*.npz' vae=runs/wam/vae.pt tasks=MT10 out=runs/wam/mt10 steps=40000
python scripts/wam_train.py wam data='data/wam/train/*.npz' vae=runs/wam/vae_ml10.pt tasks=ML10 out=runs/wam/ml10 steps=60000
python scripts/wam_train.py wam data='data/wam/train45/*.npz' vae=runs/wam/vae_ml45.pt tasks=ML45 out=runs/wam/ml45 steps=60000
#   ablation: + goal=true (goal offset in the state)
# policy in the real simulator; the scripted expert on the same episodes
python scripts/wam_eval.py policy runs/wam/mt10/wam.pt --bench MT10 --split train --episodes 50
python scripts/wam_eval.py policy runs/wam/ml10/wam.pt --bench ML10 --split test --episodes 50
python scripts/wam_eval.py policy expert --bench MT10 --split train --episodes 50
# world model on held-out episodes (+ PNG strips next to the checkpoint)
python scripts/wam_eval.py frames runs/wam/ml10/wam.pt --data 'data/wam/eval/ML10_test_*.npz'
# fine-tune on new episodes (e.g. real transitions saved with save_episodes)
python scripts/wam_train.py finetune init=runs/wam/ml10/wam.pt data='new/*.npz' out=runs/wam/ml10_ft steps=5000
```

Run two trainings at once only on two GPUs: sharing one A6000 roughly halves each run's speed.

Tests: `tests/test_wam.py` (tiny configs on CPU: shapes, the format, training, fine-tuning, the adapter inside
`WorldModelVecEnv` with the Metaworld text interface, the evaluations; collection and closed loop with metaworld only).

## Cost

On one RTX A6000: collection 4 min per pool (48 CPU workers, EGL), VAE 10 min (20k steps, batch 32), WAM ~113 ms per
step at batch 128 in bf16 (40k steps ≈ 75 min alone on the GPU, ≈ 90 min with evaluations alongside; 60k ≈ 2 h;
8 GB of GPU memory). Inference (bf16, a
GPU shared with a training run): a world step for 64 episodes takes 0.88 s with 20 DDIM steps, 0.47 s with 10, 0.27 s
with 5; `predict_action` about the same.

## Open problems

* **Held-out tasks.** The policy transfers when a held-out task reuses a demonstrated motion (ML10: sweep-into ≈ sweep /
  push; ML45: door-lock / door-unlock ≈ the door and button tasks) and fails when it needs a new one (door-close,
  drawer-open, lever-pull, shelf-place in ML10; bin-picking, box-close in ML45). The instruction embedding does not
  carry "close instead of open": ten training tasks are too few to learn language composition.
* **Blur and drift.** One-step frames are ~6 dB below the VAE's reconstruction; textures and thin objects blur, and on
  unseen tasks objects smear after a few steps. The object-offset error grows from ~1.4 cm (1 step) to ~4–6 cm (5
  steps) open loop. A larger VAE (more latent channels, a perceptual loss) and noise augmentation of the state input
  are the obvious next steps.
* **The success head** is accurate on training tasks (≈ 0.97, balanced ≈ 0.87) but misses most successes on held-out
  tasks (recall ≈ 0.2): what counts as done is task-specific.
* **Not modeled:** Metaworld's 500-simulator-step truncation (the WAM does not count simulator steps), objects other
  than the task's first one in the state, and the VLM's own unusual moves beyond the random moves in the data.

## A WAM trained on as much of Metaworld as possible

Trained on 45 of Metaworld's 50 classes (ML45's training and test tasks without ML10's five held-out ones), 1000
episodes each, half of them task-agnostic play (`--play 0.5`: `PlayPolicy` carries, pushes or pokes the task's object
whatever the task asks), 529k transitions; `model.d_model=768 model.depth=12 model.heads=12 model.value_head=true`
(132M parameters), 100k steps (6.2 h on one GPU):

```bash
python scripts/wam_collect.py train --out data/wam/big --tasks "<ML45 + ML45-test minus ML10-test>" --episodes 1000 --play 0.5
python scripts/wam_train.py vae data="data/wam/big/*.npz" tasks="<same>" out=runs/wam/big_vae.pt
python scripts/wam_train.py wam data="data/wam/big/*.npz" vae=runs/wam/big_vae.pt tasks="<same>" out=runs/wam/big \
    steps=100000 model.d_model=768 model.depth=12 model.heads=12 model.value_head=true
```

Against the 10-task WAM it is about 0.5 dB better on ML10's held-out tasks (12–18% less object error; rows above)
and about 1 dB worse on the training tasks; held-out tasks stay about 2.5 dB below training tasks. As a policy it
scores 0.82 / 0.10 (10-task WAM 0.86 / 0.15), and its success head finds 4% of held-out successes (83% on training
tasks). Its **rewards transfer**: on episodes of the ML10 held-out tasks, imagined (`scripts/probe_judge.py --tasks
ML10-test`), the value head ranks the expert's move above a random one 0.78 of the time (10-task WAM with a value
head 0.59) and the predicted object-to-goal distance ranks successful above failed episodes 0.85 (0.57–0.69). VLM-RL
through it: `docs/training/wam_rl.md`.

