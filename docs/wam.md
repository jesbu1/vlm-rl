# A small world-action model for Metaworld

`vlmrl/wam/` is a small **world-action model (WAM)** for turn-level Metaworld: one network that is both a **policy**
(it predicts the next move) and a **learned simulator** (it predicts the next frame, state and success given a move).
It works in exactly the env's spaces (`MetaWorldVecEnv(action_frame="camera")`), so it can stand in for the simulator
behind `WorldModelVecEnv` (see [World-action models](environments/world-models.md)).

## Results

One model per benchmark, 40M parameters (+ a 2.7M VAE), the same recipe for each (no per-task code). Closed loop in
the real simulator (`MetaWorldVecEnv(action_frame="camera")`, 15 moves, the WAM's policy mode with 20 DDIM steps),
50 episodes per task on the benchmark's own variations at seed 0 (`wam/eval.py::closed_loop`), next to the scripted
expert on the same episodes:

| | scripted expert | **WAM policy** | best VLM clone (for reference) |
|---|---|---|---|
| MT10 (10 tasks; variations not in training) | 0.92 | **0.91** | – |
| ML10, 10 training tasks | 0.89 | **ML10_TRAIN** | 0.89 cloned / 0.99 after RL |
| ML10, 5 held-out tasks | 0.74 | **ML10_TEST** | 0.34 cloned / 0.38 after RL |
| ML45, 5 held-out tasks | 0.92 | **ML45_TEST** | 0.30 cloned / 0.41 after RL |

The VLM clones (Qwen3.5-4B, see HANDOFF) are told the object offset every turn *and* the goal offset at the start;
the WAM gets the object offset and finds the goal in the image. The policy matches the expert it was cloned from on
the training tasks and beats it on peg-insert-side (the expert's waypoints miss the hole; DART noise teaches recovery).

RESULTS_TABLES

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
| `train45` | ML45 training (45) | 45 × 300 | ~150k | ~6 GB | 4 min |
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
factory for [VLM-RL through a WAM](training/wam_rl.md) (`env=metaworld_wam`):

```yaml
env: metaworld_wam
env_kwargs: {benchmark: ML10, start: live, prompt_style: compact_rel, action_frame: camera, object_text: true,
             goal_text: true, wam: "vlmrl.wam.adapter:make_wam",
             wam_kwargs: {checkpoint: runs/wam/ml10/wam.pt, sample_steps: 20, policy_steps: 10}}
reward: pref_vlm_judge+0.5*action_align          # action_align's reference: the WAM's action head (ref_action)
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
python scripts/wam_collect.py train --out data/wam/train --tasks MT10,ML10 --episodes 1200 --workers 40
python scripts/wam_collect.py eval --out data/wam/eval --workers 30
# VAE, then one WAM per benchmark
python scripts/wam_train.py vae data='data/wam/train/*.npz' out=runs/wam/vae.pt
python scripts/wam_train.py wam data='data/wam/train/*.npz' vae=runs/wam/vae.pt tasks=MT10 out=runs/wam/mt10
python scripts/wam_train.py wam data='data/wam/train/*.npz' vae=runs/wam/vae.pt tasks=ML10 out=runs/wam/ml10
# policy in the real simulator; the scripted expert on the same episodes
python scripts/wam_eval.py policy runs/wam/mt10/wam.pt --bench MT10 --split train --episodes 50
python scripts/wam_eval.py policy expert --bench MT10 --split train --episodes 50
# world model on held-out episodes (+ PNG strips next to the checkpoint)
python scripts/wam_eval.py frames runs/wam/ml10/wam.pt --data 'data/wam/eval/ML10_train_*.npz'
```

Tests: `tests/test_wam.py` (tiny configs on CPU: shapes, the format, training, fine-tuning, the adapter inside
`WorldModelVecEnv` with the Metaworld text interface, the evaluations; collection and closed loop with metaworld only).

## Cost

On one RTX A6000: collection 4 min per pool (48 CPU workers, EGL), VAE 10 min (20k steps, batch 32), WAM ~113 ms per
step at batch 128 in bf16 (40k steps ≈ 75 min alone on the GPU, 60k ≈ 1.9 h; 8 GB of GPU memory). Inference (bf16, a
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
