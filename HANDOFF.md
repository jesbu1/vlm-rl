# Handoff: VLM RL on Metaworld (ML10 / ML45)

State as of 2026-12-17 (runs in progress: see "Running now"). Read this first, then [`reports/vlmrl_results.pdf`](reports/vlmrl_results.pdf), which has every
result with figures and the reasoning behind each decision. The [docs site](docs/index.md) (`mkdocs serve`) explains the
code. **Progress against the research plan** (each claim's status, the numbers that decide it, what is next):
[`reports/plan_report.pdf`](reports/plan_report.pdf).

## TL;DR

- **The research plan** ([docs/research_plan.md](docs/research_plan.md)): a reasoning VLM steering a world-action model
  (WAM), RL-trained offline inside the same WAM it is deployed with. Stages with exit tests: the WAM we deploy (a
  steered policy that imagines its own steered execution), RL in imagination that improves the real policy, the core
  experiment (RL in imagination vs sim-to-real under a target-domain gap, visual first), the steering interface, scale.
  **Where Stage 0 stands (2026-12-17):** no WAM passes yet. Flex-π cannot imagine its own steered execution,
  Cosmos3-Edge does not zero-shot, and our own native WAM imagines contact outcomes given the real chunks but not in its
  closed loop, while its steered policy still fails the task-success test (details below).

- **Goal:** get a VLM policy to work on Metaworld **ML10 / ML45** with as little engineering as possible: no per-task
  code, only levers that apply to every task.
- **What works (best recipe):** clone Metaworld's scripted experts with Qwen3.5-4B (LoRA), telling the policy every turn
  where the task's object is relative to the hand (Metaworld's own observation) and, at the first turn, where the goal
  is, with camera-aligned axes and the text history; then RL at lr 2e-6 until it plateaus. Converged: **ML10 0.99
  training / 0.38 held-out, ML45 0.86 / 0.41**, zero-shot on the held-out tasks (image-only clones: 0.60 / 0.02 and
  0.49 / 0.12; the experts score 0.91 and 0.82 on the training tasks through this interface). All converged numbers:
  the "converged" table in the PDF. The flags are under "Running things" below.
- **PEAR's checkpoint transfers best, untrained.** `mit-han-lab/Qwen3.8-27B-PEAR` with the same interface (object + goal,
  history, camera axes, scene notes; thinking): zero-shot ML10 held-out 0.50 at low reasoning effort and **0.67 at
  xhigh** (30 episodes; 0.37 on 100 at low), ML45 held-out 0.28–0.34, with lower training-task success than our clones
  (0.24–0.43). RL from it on ML10 / ML45 runs on 4-GPU L40S lanes (no H100s needed; see "Running things"): ML10
  converged at 0.60 / 0.38; ML45 was stopped on Dec 15 at 0.54 / 0.56 (step 220, 100 + 100 episodes). PDF section
  "Starting from PEAR's checkpoint".
- **A world-action model (WAM) stands in for the simulator.** `vlmrl/wam` (`docs/wam.md`): a 40M-parameter latent
  diffusion WAM after Cosmo's small WAM, one move per call, trained on the scripted experts with noise. As a policy in
  the simulator: MT10 0.91 (expert 0.92), ML10 0.86 / 0.15, ML45 0.75 / **0.44** (training / held-out); as a world
  model, frames 6 dB better than copying the last one. `env=metaworld_wam` runs VLM-RL through it, evaluated in the
  simulator (`docs/training/wam_rl.md`). **Held-out tasks reach the simulator's level** with `pref_wam_obj` (the
  ground-truth preference computed from the WAM's predicted state), online from real resets: ML10 0.33 → 0.40
  (simulator 0.38), ML45 0.31 → 0.41 (simulator 0.41); training tasks do not improve. VLM judges cannot score imagined
  frames (≤ 0.58 at any size or format). **One move per imagined episode** (`max_turns=1`) collapses `pref_wam_obj`
  (0.89 → 0.24: grasps never move the object within one move); a value head (`model.value_head`, `pref_wam_value`)
  avoids that but, learned from ten tasks, erodes held-out (0.15). **A WAM trained on as much as possible** (132M, 45
  Metaworld classes without ML10's held-out five, half task-agnostic play): its value and geometry rank moves of unseen
  tasks almost as well as training ones (one-move value 0.78 vs 0.59 for the 10-task WAM), and one-move
  `pref_wam_value` through it keeps held-out (0.36), but no run raises held-out success (online `pref_wam_obj` 0.91 /
  0.32). The policy still practises only the ten training tasks, and the simulator itself gets 0.38 from them: on
  Metaworld the limit is training-task transfer, not the world model. PDF section "A world-action model for Metaworld".
- **LIBERO through Flex-π (6B WAM; `docs/environments/libero.md`).** Its LIBERO checkpoint runs here as a policy and as
  a *steerable controller*: the VLM's turn-level hand moves (xyz cm + grip) are inpainted into its action chunks
  (`vlmrl/flexpi`), best with a 3 cm trust region (`trust`). **Online VLM-RL in the simulator** (`env=libero`,
  Qwen3.5-4B, object positions in the text, GRPO from a demo-waypoint clone, 90 steps): main set 0.64 → 0.78, LIBERO-PLUS
  0.75 → 0.95; against Flex-π alone (0.71 / 0.94) it wins only under LIBERO-PRO's position swaps (0.59 vs 0.07). The
  training ran on a server with four bugs (garbled frames, dropped objects, render noise after evictions, the original
  instruction on the paraphrase suite), all fixed; only the final evals are clean. **Flex-π as a world model: no-go,
  both ways tried.** The released checkpoint ignores given actions, and a LoRA fine-tune (two conditioning paths,
  ~11.7k samples incl. counterfactual branches) still imagines nearly the same future for any chunk. Taught to imagine
  its own `trust` execution of a command (command features, command maps or a goal slot, LoRA, a pair loss; ~240 L40S
  GPU-hours), the imagined hand follows the command only on training states and only with a high-noise video schedule
  (own-closer 0.62–0.68, bar 0.8), not on held-out states (own-vs-other loss gap ≤ 0.5%). **`trust` stays** the
  baseline controller and the executor when another model imagines. For that (and for distillation, below): **24,000
  `trust` branches** from 4,000 demonstration states (libero_spatial / libero_object tasks 0–6, demonstrations 0–44,
  six commands each; gripper–object contact in 0.55 of rows, an object moved > 1 cm in 0.61 of traces), in the native
  WAM's shard format (`scripts/flexpi_native.py`).
- **NVIDIA Cosmos3-Edge (4B) as the WAM: zero-shot no-go** (`docs/environments/libero.md`, "Cosmos3-Edge"). Its LIBERO
  action slot is untrained; through its DROID Franka domain with a fitted action frame, the imagined wrist view follows
  the move (own-closer 0.74–0.75 over 648 counterfactual branches on training, held-out and LIBERO-PRO states; bar
  0.8), the agentview, sideview, tracked hand and tracked object do not (0.51–0.61), and the gripper is not imagined
  (0.52). A fine-tune would mean teaching it a new embodiment at NVIDIA's recipe scale (16 GPUs); not started.
- **Our own turn-level WAM on LIBERO imagines given moves, but RL through it does not improve the policy**
  (`env=libero_wam`, `configs/experiment/libero_wam.yaml`, PDF section "Our own WAM on LIBERO"). `vlmrl/wam` at 132M
  with a value head, trained on 31,000 simulator episodes over 124 tasks (expert with noise, counterfactual moves, half
  play; held-out tasks, LIBERO-PRO and LIBERO-PLUS excluded), every move executed by the straight-line controller (no
  Flex-π). It imagines the given move on training, held-out and LIBERO-PRO states (predicted hand closer to its own
  move's real outcome 0.99, goal object 0.87–0.88), and its value-first reward (`pref_wam_value_reach`) ranks moves
  0.69–0.82, as well as imitating the true expert. One-move offline VLM-RL through it: value-first holds the clone
  (main set 0.63 → 0.66 at the plateau, 96 episodes per eval), object-then-reach collapses (0.68 → 0.16). With 4
  imagined moves per episode both collapse by exploiting the WAM, toggling the gripper (value-first 0.67 → 0.45 by step
  55; object-then-reach 0.69 at step 20 → 0.01–0.05). The straight-line WAM line is closed.
- **The WAM we deploy: no go yet after five rounds** (`vlmrl/wam` on native 20 Hz chunks; one network that is both the
  steered policy and the imaginer of its own steered execution; `docs/environments/libero.md`, "The WAM we deploy";
  table of rounds in the PDF). #1, the steered policy, fails: `trust`-steered demonstration waypoints at most 0.65
  (20 episodes; bar 0.9, Flex-π `trust` 0.95), LIBERO-PRO swaps at most 0.40 / 0.50 (bar 0.7). #2, imagination: given
  the real executed chunks, the world model now tells the commands' contact outcomes apart (own-closer 0.85 on held-out
  tasks, 0.77–0.79 on training tasks), but its closed loop does not (about 0.61 held out): the imagined executor's
  later chunks come from imagined frames and drift. Advantage conditioning broke the unsteered prior (0.53 → about
  0.2: every chunk became a policy label). Next (running): distil Flex-π `trust`'s execution into the steered policy,
  then policy self-forcing.
- **Mid-training the steering VLM, round 1** (`docs/training/midtraining.md`; Qwen3.5-4B on LIBERO, straight-line
  executor, 181 of 185 GPU-hours). **Answer-only mid-training on the 122 training tasks, then the usual clone (M1a), is
  best:** main set 0.67 (192 episodes), domain R 0.57 (192), LIBERO-PLUS 0.70 (96), against 0.60 / 0.56 / 0.68 for
  the same clone without mid-training and 0.58 / 0.48 / 0.58 for the recipe clone on the same stack. **Templated motion
  reasoning in the reply hurts** (0.16–0.34 on the main set): rationales learned from successful episodes claim a hold
  in about 40% of the turns where nothing is held, so missed grasps are narrated as successes. Perception targets bias
  yes / no answers to "No." (RoboSpatial 0.31–0.34 after stage A vs the base's 0.47); CV-Bench shows no forgetting.
  Image-only clones fail (0.00–0.05). **The serving stack matters:** the vLLM nightly that Molmo3 needs costs the recipe
  clone 0.06 on the main set and 0.16 on LIBERO-PLUS (different GDN prefill kernels and prefix caching; greedy vLLM is
  not batch-invariant: the same adapter scored 0.54 and 0.49); pins proposed (`gdn_prefill_backend=triton`, no prefix
  caching, `VLLM_BATCH_INVARIANT=1`), not yet verified.
- **A robot-pretrained backbone does not help: Ora-BF16 closed.** Amazon FAR's Ora-BF16 (Qwen3.5-9B mid-trained on
  robot experience) in the 9B recipes on ML10: the object-and-goal clone 0.84 / 0.28 after cloning and 0.88 / 0.22 at
  RL step 60 (Qwen3.5-9B: 0.85 / 0.38 and 0.92 / 0.31; 200 + 100 episodes); RL with short reasoning from the base
  0.14 / 0.18 at step 60 (Qwen3.5-9B 0.20 / 0.33; 100 + 100). Qwen3.5 stays the backbone.
- **Before that (image only):** cloning reached 0.73 on ML45's training tasks and 0.69 on ML10's, but held-out tasks
  stayed low. The best ML45 clone scores 0.12 on its 5 held-out tasks, and only on tasks that
  look like training tasks (door-lock, door-unlock). ML10's held-out tasks are ~0 for every cloned policy. The clones do
  read the instruction: with another task's instruction their training-task success falls by half or more. They fail
  held-out tasks because those need motions no training task demonstrated (ML10 never shows pulling a drawer open).
  Cloning replays motions task by task; the held-out gains came from RL with reasoning from the base model (below).
- **Earlier lead (cloning): state the goal once and keep the text history.** The first turn gives the goal relative to the hand in
  text, and every earlier turn's text stays in context (only the latest image). On ML10 this raised the held-out tasks
  from 0.02 to **0.22** (door-close 0.84, sweep-into 0.18) and the training tasks from 0.61 to 0.70. The policy
  dead-reckons: it replies with the remaining offset each turn, and "move the hand to the goal" carries over to
  door-close. **The stated goal does the work:** the same history without the goal in text gives 0.01 on held-out tasks
  (training 0.66). ML45 did not gain (0.07 held-out vs 0.12).
- **Finding the goal itself does not transfer.** Trained to state the goal before each move (`compact_rel_locate`, the
  estimate cloned from the true offset), the policy finds training-task goals within 1–3 cm but misses held-out ones by
  26–31 cm, and held-out success stays at 0.01–0.03. Within a training task the goal moves only 0–7 cm, so the policy
  memorizes each task's goal instead of learning to find a marker.
- **Is cloning necessary? So far yes.** RL alone learns one or two ML10 tasks (drawer-close, a little reach; ~0.10 on
  the training tasks), with 16 or 32 groups per step, and nothing on ML45.
- **Best result: clones told where the object is transfer.** The standard 4B cloning recipe (400 steps), but every
  turn states the task's object relative to the hand (`+env_kwargs.object_text=true`; Metaworld's own observation), the
  goal offset at the start (`+env_kwargs.goal_text=true`), camera-aligned axes (`+env_kwargs.action_frame=camera`) and
  the text history (`max_frames=null max_images=1`). Right after cloning: **ML10 0.89 / 0.34** (training / held-out),
  **ML45 0.78 / 0.30**, against 0.60 / 0.02 and 0.49 / 0.12 for image-only clones; object only (no goal) ML10 0.74 / 0.17.
  Held-out drawer-open 0.41 and shelf-place 0.30, never solved before. **RL from these clones (lr 2e-6) raises both**:
  converged at ML10 0.99 / 0.38 (peak 0.42; drawer-open ~0.5, shelf-place ~0.3) and ML45 0.86 / 0.41 (peak 0.48;
  box-close ~0.45, door-lock 0.56–0.89). Object only, no goal: ML10 0.91 / 0.19, ML45 0.84 / 0.15.
  Runs: `metaworld-objgoalclone-q35-ml10`, `-ml45`, `metaworld-objclone-q35-ml10`, `-ml45`
  (all converged). This is the recipe to build on. Running at handoff: the same with Qwen3.5-9B
  (`metaworld-objgoalclone-q35-9b-ml10`, `-ml45`), and 9B clones with a one-sentence reason before each move
  (`bc_rationale=true`, `compact_rel_reason`, `scene_notes`; `metaworld-objgoalreasonclone-q35-9b-ml10`, `-ml45`), to
  combine the clones' grasping with the reasoning route's transfer (door-close).
- **Also transfers: an untrained reasoning model, told where the object is.** Zero-shot, no training:
  Qwen3.5-9B with a short reason before each move, camera-aligned axes (`env_kwargs.action_frame=camera`), the scene's
  conventions stated (`scene_notes`), the text history and the task's object relative to the hand each turn
  (`object_text`; Metaworld's observation has it, the ML benchmarks hide only the goal) scores **0.18 on ML10's held-out
  tasks** (clones 0.02), including lever-pull and sweep-into, which no clone solves. **RL from it raises the held-out
  tasks with the training tasks**, the first held-out gain from training in this project. Converged (plateau rule):
  ML10 held-out 0.12 → 0.24 with the object only, **0.11 → 0.30 with the goal offset at the start** (training
  0.09 → 0.34, learning pick-place 0.31 and push 0.43); ML45 training 0.20 → 0.31–0.32 but held-out only 0.15–0.20 →
  0.20–0.21, because on ML45 only pressing and turning tasks are learned (8 groups per step over 45 tasks; a 24-group
  continuation is running) (`metaworld-rlobj-q35-9b-ml10`, `-ml45`,
  `metaworld-rlobjgoal-q35-9b-ml10`, plus `metaworld-rlobjgoal-q35-9b-ml45` and `metaworld-rlobjkl-q35-9b-ml45` (KL 0.05
  to the base); all running toward convergence, capped at 300 steps). The ML10 gain is mostly door-close. Probe results:
  `reports/data/probes.json`, table in the PDF. **This is the route to push next** (more steps, ML45, larger base).
- **More tasks do not fix it.** Clones on 10 random ML45 training tasks transfer as much as on all 45 (0.11 vs 0.12 on
  ML45's held-out tasks); 20 random tasks give 0.04, and 10 tasks hand-picked as motion look-alikes 0.01.
- **Other lead:** **reasoning learned by RL.** RL from the *base* model (no cloning), with one or two
  sentences of reasoning before each move, learned drawer-close in 30 steps and solved the held-out door-close at 0.52
  (answer-only clones: 0.04). It did **not** hold: at step 40 door-close was back to 0.04 while the training tasks kept
  improving. The reasoning still read the instruction correctly, but the moves drifted toward the training tasks'.
  Making such transfer stick is open.
- **Policy code (X-as-Policies) transfers too.** A code writer writes a `class Program` per task that drives the simulator through move / gripper primitives, reading the object's and goal's positions ([docs/harness/x_as_policies.md](docs/harness/x_as_policies.md), `env=xap_metaworld`). Zero-shot Qwen3.5-27B: ML10 0.52 / 0.50, ML45 0.41 / 0.46; one hand-written 10-line generic program (grab the object, carry it to the goal) 0.70 / 0.61. GRPO on the program writer (one program per rollout): Qwen3.5-9B 0.12 / 0.19 → 0.67 / 0.57 (converged), Qwen3.5-27B 0.51 / 0.56 → 0.96 / 0.77 at step 270 (stopped on Dec 15, held-out still rising), by converging on programs like that generic one. With ASPIRE's harness and a skill library (`env=metaworld_code`) RL takes a 9B writer to 0.97 / 0.79 once regularised (lr 2e-6 or KL 0.05; at lr 1e-5 held-out peaks at 0.82 and decays to 0.57). Code as policy is a baseline only, not the project's direction.
- **Protocol: held-out tasks are zero-shot.** No adaptation phase on the held-out tasks (no RL or cloning on them),
  by the project owner's decision; every held-out number here and in the PDF is zero-shot. On LIBERO the held-out
  tasks (libero_spatial / libero_object 7–9), LIBERO-PRO and LIBERO-PLUS are zero-shot too: never in any policy's or
  WAM's training data.

## The system in one paragraph

Each turn the model sees the task instruction, one 224×224 camera frame and a short state line (`Gripper: open. Last move:
dx=+2.0, dy=…`), and replies with a hand move in cm as JSON (`{"dx": 3.0, "dy": -2.0, "dz": -1.0, "grip": "open"}`). A
waypoint controller executes it. Earlier turns are not in the context (`max_frames=1`). Training is GRPO: groups of 8
rollouts from the same start, rewards z-scored within the group, REINFORCE on the exact sampled token ids, rollouts
served by vLLM (LoRA hot-loaded each step). The reward is a preference ranking from Metaworld's ground truth
(`pref_mw_obj`: a valid reply beats an invalid one, then success, then the object ending ≥ 1 cm closer to its goal, then
the dense reward). Behaviour cloning drives Metaworld's scripted expert (`metaworld.policies`) through the same text
interface and fine-tunes on its replies before RL.

## Repo map

| Path | What |
|---|---|
| `vlmrl/trainer.py` | `TrainConfig` (every knob), the GRPO loop, `behaviour_clone` (BC / DAgger / DART / `bc_rationale`), eval, per-task eval metrics |
| `vlmrl/rollout.py` | multi-turn rollouts (`rollout_pooled`), `expert_rollout` (scripted expert through the text interface) |
| `vlmrl/envs/metaworld.py` | the Metaworld env (batched, controller, rendering, `train_seeds`), prompt styles (`compact_rel`, `compact_rel_reason`), `oracle_action` (the scripted expert as one of our actions) |
| `vlmrl/rewards.py` | `pref_mw_obj`, `pref_mw` and the preference machinery; `action_align`, `pref_vlm_judge` (for imagined rollouts) |
| `vlmrl/wam/`, `vlmrl/envs/metaworld_wam.py` | the Metaworld world-action model (data, training, adapter, evals) and the env that runs VLM-RL through it |
| `vlmrl/flexpi/`, `vlmrl/envs/libero.py`, `vlmrl/envs/libero_wam.py`, `vlmrl/envs/remote.py` | Flex-π (LIBERO): runtime, chunk steering, simulator moves, HTTP server, the one-step world-model server (`wam.py`); `env=libero`, `env=libero_wam`; generic remote `VecEnv` / WAM client |
| `vlmrl/wam/native.py`, `vlmrl/wam/native_wam.py` | the deployed LIBERO WAM on native chunks: model inputs, steering, the executor and its imagination (`imagine_moves`) |
| `vlmrl/midtrain/`, `vlmrl/cosmos/` | mid-training data (motion rationales, perception targets, recovery relabels); the Cosmos3-Edge probe |
| `vlmrl/policy.py`, `vlmrl/vllm_client.py` | the HF trainer policy (LoRA / full) and the vLLM rollout client |
| `configs/experiment/metaworld_ml{1,10,45}.yaml` | benchmark presets (eval sets and sizes) |
| `configs/sweeps/metaworld_recipe.yaml` | **the recipe** (all current defaults, with the evidence for each in its header) |
| `configs/policy/qwen35_4b_lora_mlp.yaml` | the policy preset used for almost everything (Qwen3.5-4B, LoRA rank 64 on the MLPs) |
| `scripts/batch_submit.py`, `scripts/job_entry.py`, `scripts/sweep.py` | cloud submission, the container entry, multi-run lanes |
| `scripts/make_results_pdf.py`, `reports/` | the results PDF (figures drawn from wandb) |
| `scripts/make_project_report.py`, `scripts/report_notes/*.md` | the wandb report (text in the notes, live panels) |
| `tests/` | `pytest -q`; Metaworld rendering tests skip without a renderer |

## Setup on your own machines

**Hardware.** One run needs **2 GPUs**: the trainer on one, its vLLM rollout server on the other. Ours were 48 GB GPUs
(L40S); A6000 / A100 / H100 class works the same. On that pair one cloning step (64 expert episodes) takes ~1.4 min
and one RL step (128 episodes × 15 turns) ~6–8 min, so 400 cloning steps are ~9–10 h and 100 RL steps another ~10–13 h. A machine with 2k GPUs runs k experiments side by side (`--lanes k`).

**wandb.** Use your own: `wandb login` (or `WANDB_API_KEY=...`), plus `WANDB_BASE_URL=...` only for a self-hosted
server. Runs go to your default entity; set `WANDB_ENTITY=<your team>` to pick another. The environment wins over the
configs, so sweeps that still name our entity log to yours. `WANDB_MODE=offline` disables logging; everything is also
written to each run's directory (`metrics.jsonl`, eval transcripts and videos).

**Code and tests (any machine, CPU is fine):**

```bash
uv venv -p 3.11 .venv && uv pip install -p .venv -e ".[pointmaze,offline,lora,wandb,dev]"
.venv/bin/python -m pytest -q          # a few minutes; Metaworld and GPU tests skip
```

**Training: use the Docker image** (recommended). It pins both environments: the trainer, with Metaworld 3.1.1 on
mujoco 3.3 and flash-linear-attention for Qwen3.5; and vLLM, in its own venv at `$VLLM_BIN`. Getting the same stack outside
Docker is possible ([installation](docs/getting-started/installation.md)) but is where most setup time goes.

```bash
git commit ...                          # the image is built from the committed tree only
PUSH=0 docker/build.sh vlmrl:$(git rev-parse --short=12 HEAD)
docker run --rm vlmrl:<tag> python -m pytest -q -p no:cacheprovider tests/test_sweep.py tests/test_policy.py tests/test_metaworld.py
docker run --rm -e MUJOCO_GL=osmesa -e PYOPENGL_PLATFORM=osmesa vlmrl:<tag> python -m pytest -q tests/test_metaworld.py
```

The second test command runs the rendering tests on CPU. On a GPU host, `--gpus all` with the default `MUJOCO_GL=egl`
works too.

## Running things

**The recipe on ML10 / ML45** (cloning, then RL), on 2 local GPUs:

```bash
docker run --rm --gpus '"device=0,1"' --shm-size 32g -e WANDB_API_KEY -e WANDB_ENTITY \
    -v $PWD/out:/out -v $HOME/.cache/huggingface:/root/.cache/huggingface vlmrl:<tag> \
    python scripts/sweep.py configs/sweeps/metaworld_recipe.yaml --lanes 1 --out_root /out/runs --sync_root /out/sync \
    --only 'metaworld_ml10' --set bc_steps=400 --set lr=2e-6 --group mytest-ml10
```

- **Best recipe so far** (object and goal in text): add `--set env_kwargs.prompt_style=compact_rel --set
  +env_kwargs.action_frame=camera --set +env_kwargs.object_text=true --set +env_kwargs.goal_text=true --set
  max_frames=null --set max_images=1` to the command above.
- `--only` is a regex over run names. Use `'metaworld_ml1$'` for ML1: `'metaworld_ml1'` also matches ml10.
- Keys missing from a preset need `+key=value`, and keys inside `eval_sets` need `++` (Hydra struct mode).
- Re-running the same command resumes unfinished runs from `resume/state.pt`.
- Outputs land in `out/runs/<group>/<run>/`:
  - `metrics.jsonl`, every step;
  - `episodes/`, eval transcripts and videos;
  - `ckpt_bc/`, the clone, saved right after cloning;
  - `ckpt_step<N>/`, periodic checkpoints.
- `out/sync/` holds the per-step weights handed to vLLM; it can be deleted.

**Re-use a saved clone:** `--set "init_adapter='/out/runs/<group>/<run>/ckpt_bc'"` (a local dir or an `s3://` URI). Add
`--set bc_steps=N` to clone further from it, or leave cloning off to go straight to RL. **Our checkpoints stay in our
cloud storage and are not shared**: re-create a clone with the commands here (~9–10 h for 400 cloning steps).

**Eval only** (e.g. a bigger per-task eval of a clone): `--set steps=0`, the `init_adapter` above, and
`--set ++eval_sets.train_tasks.episodes=270 --set ++eval_sets.heldout_tasks.episodes=100`. Per-task success is logged as
`eval/<set>/task/<env>/success`.

**Reasoning variants:**
- Short reasoning in every reply: `env_kwargs.prompt_style=compact_rel_reason`, `max_new_tokens=256`.
- RL-only reasoning (the most promising thread): that, plus no `bc_steps`, `lr=1e-5`, `temperature=1.0`.
- Cloning with reasons: that, plus `bc_rationale=true` (the base model writes a reason for each expert move).
- Native thinking (`chat_template_kwargs.enable_thinking=true`) is not usable as is (below).
- Goal stated in text once, with the text history kept: `env_kwargs.prompt_style=compact_rel_goal --set max_frames=null
  --set max_images=1`. Only the latest image is in context; every earlier turn's text stays.
- Goal read from the image: `env_kwargs.prompt_style=compact_rel_locate`. Each reply states the goal offset, then the
  move; cloning trains the estimate on the true offset, and evals log its error (`eval/<set>/goal_err_cm`).
- Camera-aligned moves for reasoning models: `+env_kwargs.action_frame=camera` (+dx right in the image, +dy away from the
  camera, +dz up). With the default world axes, Qwen3.5-9B's thinking loops on the axis description.
- Fewer training tasks: `+env_kwargs.train_tasks=[door-open,dial-turn,...]` (training and the training-task eval use
  only these; held-out tasks unchanged).
- 27B models (PEAR's checkpoint `policy=pear_27b_lora_mlp`) on 48 GB GPUs: `configs/sweeps/metaworld_pear.yaml` with
  `--gpus 4 --gpus_per_lane 4` (trainer split over two GPUs, vLLM tensor-parallel over two). LoRA alone is not enough: the
  frozen bf16 base (~55 GB) must still fit.
- Zero-shot probe of any base model, vLLM only (no trainer copy, so 27B+ fits): `scripts/probe_zero_shot.py`.
- Adaptive task sampling: `task_sampling=adaptive` (tasks drawn by p(1 − p) of their recent rollout success, plus a
  uniform floor).
- VLM-RL through the world-action model instead of the simulator: `configs/sweeps/metaworld_wam_rl.yaml` (online /
  offline starts × rewards; the clone, WAM checkpoint and episode shards are passed with `--set`, local paths or
  `s3://`). Train the WAM itself with `scripts/wam_collect.py` / `wam_train.py` / `wam_eval.py` (commands in
  [docs/wam.md](docs/wam.md)). Check a reward for imagined rollouts first with `scripts/probe_judge.py`.
- Diagnostics: `+env_kwargs.swap_instructions=true` (each task gets another task's instruction) and
  `+env_kwargs.goal_marker_scale=0` (hides the goal markers; 1.0 is Metaworld's size).

**Several runs at once:** a sweep's grid (or several `--only` patterns) on `--lanes k` with 2k GPUs; lane i uses GPUs 2i
(trainer) and 2i+1 (vLLM). `--gpus_per_lane 1` shares one GPU between both, for small models only.

**Cloud (optional).** The same image runs on AWS Batch or SageMaker; see [docs/training/batch.md](docs/training/batch.md)
and [docs/training/sagemaker.md](docs/training/sagemaker.md). Account settings go in a git-ignored
`configs/sagemaker/local_batch.yaml`. Its `env:` block, e.g. `WANDB_BASE_URL` / `WANDB_ENTITY`, is passed to every job,
and so are `secret_env` (e.g. `WANDB_API_KEY`), copied from your shell at submit time.

## What we learned (keep these defaults)

| Setting | Value | Why (details in the PDF) |
|---|---|---|
| controller `gain` | **0.5** | at 1.0 the hand overshot and lifted while dragging; the scripted expert succeeded only 0.63 on push (0.97 at 0.5) |
| cloning steps | scale with the number of tasks | ML10: 0.10 / 0.38 / 0.52 / 0.69 on training tasks at 30 / 100 / 200 / 400 steps (saturates by 800) |
| `train_seeds` | **10** | variations from 10 benchmark seeds; on ML1 push the clone went from 0.94 / 0.28 (training / held-out positions) to 0.62 / 0.69; ML10/45 held-out tasks are other task classes, so nothing leaks |
| reward | `pref_mw_obj` | `pref_mw` (dense reward only) taught push to grip the puck and hold still |
| RL `lr` from a clone | **2e-6** | 1e-5 erodes held-out positions and decays after ~80 steps; 2e-6 keeps the clone |
| `temperature` | 1.0 from a clone, 1.2 from scratch | a clone already explores; from scratch, low-entropy models never vary their moves |
| `loss_agg` | `traj_mean` | token-mean collapsed small models (failed episodes carry most tokens) |
| `adv_min` | unset | positive-only advantages reinforce above-average *failures* and hurt ML10 |
| `adv_mode` | `zscore` (GRPO) | `reinforce_pp` (REINFORCE++-baseline: one std over the batch) performed the same from clones at lr 2e-6 (ML10 0.64 vs 0.63, ML45 0.53 vs 0.52 on training tasks); Dr. GRPO (`center` + `token_mean`) from the ML10 object-and-goal clone transfers worse: 0.96 / 0.30 at lr 2e-6 and 0.98 / 0.23 at lr 6e-6 at step 120 (200 + 100 episodes) vs GRPO's converged 0.99 / 0.38 |
| DAgger | don't | the experts are threshold state machines; their labels in the clone's own states contradict each other |
| native thinking | don't | Qwen3.5-4B's thinking loops and never closes within 4096 tokens (87% invalid) |

## Gotchas

- **Jobs stuck RUNNABLE on our own Batch queue** may be our compute environment's `maxvCpus`, not AWS capacity: two
  g6e.48xlarge (192 vCPUs each) fill 384. The cap is now 768; check `desiredvCpus` against `maxvCpus` first.
- **The repo is public.** No bucket names, account ids or keys in committed files: pass `s3://` inputs with `--set` at
  submit time, and keep account settings in the git-ignored `configs/sagemaker/local*.yaml`.

- **Evals are noisy.** vLLM greedy decoding isn't bit-exact across runs; the same clone scored 0.12, 0.16 and 0.31 on
  held-out push positions. One 32-episode eval is ±0.15. Pool evals, use the larger per-task evals, and watch the 128
  training rollouts per step.
- **Metaworld ML1 seed overlap.** Seed 1's training variations *are* seed 0's test variations. `train_seeds` drops
  anything within 1 cm of a held-out variation; keep that if you add data.
- **Cloning longer trades transfer for fit.** ML45 at 400 / 800 cloning steps: 0.57 / 0.73 on training tasks, but
  0.12 / 0.056 on held-out tasks. The checkpoint that transfers best isn't the one that scores best on training tasks.
- **A few tasks are partially observable for the VLM.** The goal is visible in the image for almost every task
  (Metaworld's hidden goal only affects the state vector, which the VLM never sees), but sweep's goal is never in view
  and dial-turn, plate-slide-side, stick-push and stick-pull's are tiny or sometimes outside the crop.
  `env_kwargs.goal_marker_scale=2.0` fixes most of them; see "Observability" in
  [docs/environments/metaworld.md](docs/environments/metaworld.md). All runs so far used markers ×1.
- **Some ML45 training tasks are expert-limited.** The scripted expert fails handle-pull-side, lever-pull and stick-push
  through our interface. Cloning cannot fix these.
- **Metaworld 3.1.1 needs mujoco 3.3** (incompatible with 4). The image pins it.
- **Concurrent contributors.** Another agent commits to `main` (the SmolVLM maze study, `takeaways:` commits). Always
  `git pull --rebase` before pushing; never force-push. The repo is public: keep account IDs, bucket names and keys out of
  committed files (they belong in `configs/sagemaker/local*.yaml`).

## Running now (2026-12-17)

| Run | What it tests | Where it stood |
|---|---|---|
| The deployed WAM's next rounds (puget, one GPU; chained) | (1) distillation: Flex-π's 24,000 `trust` branches as steered-policy labels (`split_batch` + `distill_rows`; the unsteered prior on its own labels), so one model executes like `trust` and imagines its own execution; (2) policy self-forcing (`p_rollout_policy`: policy samples conditioned on the model's own rollout) from the better of the distilled model and cf2; each followed by go / no-go #1 and #2 | the last finished round, cf2 (+ the trust branches as world data): #1 `trust` waypoints 0.375, unsteered 0.50, LIBERO-PRO swaps 0.40 / 0.50; #2 contact own-closer 0.58 / 0.61 closed loop, 0.79 / 0.85 given the real chunks (training / held-out) |
| Mid-training round 2 (proposed; **awaits the project owner's approval**, nothing submitted) | the pinned-stack check (~3 GPU-hours), pinned re-evaluations of the key arms (~8), the cut arms (M1, M1-img, M0-answer-img), the M1a-when-needed clone (reasoning only at decision points, recovery relabels), then GRPO from M1a and M1a-when-needed with M0-answer as the control (~60); about 80 GPU-hours in all | round 1 final (`docs/training/midtraining.md`): M1a 0.67 / 0.57 / 0.70 (main / R / LIBERO-PLUS) |

Stopped since the last handoff: RL from PEAR on ML45 (low effort 0.54 / 0.56 at step 220; adaptive sampling 0.55 / 0.57
at 120; medium effort 0.53 / 0.45 at 110), the 27B X-as-Policies writer (0.96 / 0.77 at step 270) and RL from the 9B
with native thinking (0.22 / 0.24 at step 120, 0.34 / 0.27 at 100), on Dec 15 to free capacity (100 + 100 episodes each);
the Dr. GRPO pair and the Ora-BF16 pair (results above); the four turn-level LIBERO WAM RL runs (results above).

RL runs are checked against the plateau rule (training and held-out 3-eval means no higher than 60 steps earlier +
0.02, after step 120) and stopped when it holds.

## State at handoff (2026-11-24)

Our runs live in our wandb and cloud storage, which you will not have access to. **Everything they showed is in
[`reports/vlmrl_results.pdf`](reports/vlmrl_results.pdf), and the run histories behind every figure are cached in
`reports/data/runs.json`** (per-step metrics of ~60 runs), so you can re-plot or re-analyse them without access.

Still running when this was written:

| Run (our wandb group) | What it tests | What to look for |
|---|---|---|
| `metaworld-rlreason-q35-ml10` | RL only with short reasoning, from the base model, 150 steps | held-out door-close was 0.52 at step 30, 0.04 at step 40, 0 at 50–60; training tasks stalled at 0.10. The same on ML45 got no signal at all and was stopped |
| `metaworld-adv-reinforce_pp-ml10-clone400` / `metaworld-adv-zscore-ml10-clone400` (and `-ml45-`) | REINFORCE++ vs GRPO advantages from the same 400-step clone, identical settings | no difference through step 40 (both keep the clone and drift slightly up); final numbers at step 60 |
| `metaworld-adv-reinforce_pp-ml10-rlreason` | REINFORCE++ for RL-only reasoning on ML10 | slightly slower than GRPO so far (0.03 vs 0.07 at step 30) |

| `metaworld-recipe-q35-9b-ml45`, `-ml10` | Qwen3.5-9B (`policy=qwen35_9b_lora_mlp`) with the same recipe | clones: ML45 0.51 / 0.08 (4B 0.49 / 0.12), ML10 0.67 / 0.02 (4B 0.61 / 0.02): slightly better fit, no transfer gain from scale |
| `metaworld-swap-ml45-clone400`, `metaworld-swap-ml10-clone400` (done) | the 4B clones evaluated with swapped instructions (`env_kwargs.swap_instructions=true`) | training tasks fell 0.49 → 0.11 (ML45) and 0.61 → 0.28 (ML10): the clones read the instruction |

| `metaworld-goalhist-q35-ml10`, `-ml45` | goal offset in text at the start + text history (only the latest image), 400 cloning steps then RL at lr 2e-6 | (done) ML10: held-out 0.22 over steps 0–60 (one-frame clone 0.02; door-close 0.81, sweep-into 0.20), training 0.70 at the clone (0.61), 0.71 with RL. ML45: held-out 0.03 at the clone, 0.12 by RL step 60 (one-frame clone 0.12), training 0.61 → 0.67 (0.49) |
| `metaworld-locate-q35-ml10`, `metaworld-locatehist-q35-ml10` | `compact_rel_locate`: each reply states the goal offset, then the move; cloning trains the estimate on the true offset; nothing about the goal is given. One frame / text history. 400 cloning steps, then RL at lr 2e-6 | clones: training 0.65 / 0.69 (one frame / history), held-out 0.03 / 0.01; median goal error 3.4 / 1.3 cm on training tasks, 31 / 26 cm on held-out tasks. RL running (no change through step 20) |
| `metaworld-histonly-q35-ml10` | the same text history **without** the goal in text | (done) clone: training 0.66 (reach 0.85), held-out 0.01 (door-close 0/20); after 60 RL steps 0.74 / 0.01. The history alone transfers nothing |
| `metaworld-rlonly-q35-ml10-g32` | RL only (no cloning) on ML10 with 32 groups per step (~3 per task, twice the usual), temperature 1.2, lr 1e-5, 300 steps | through step 170: training tasks 0.08–0.10 from step 40 on (drawer-close 1.0, reach 0.1–0.25), held-out 0–0.01, the same plateau as with 16 groups. Watch whether it moves by step 300 |
| `metaworld-nomarker-ml45-clone400` (done) | the 4B ML45 clone evaluated with the goal markers hidden | training tasks 0.49 → 0.40: point-goal and opening/pulling tasks need the marker, closing/pressing and held-out tasks do not |

Finished just before handoff: cloning with one-sentence reasons (`metaworld-reasonbc2-q35-ml10`, `-ml45`) matched the answer-only clones on training tasks (ML10 0.62, ML45 0.47) but not better on held-out tasks (0.03, 0.05).

The project owner can add their final numbers to the PDF.

Numbers to reproduce on your machines (Qwen3.5-4B, LoRA on the MLPs):

| Setup | Training tasks | Held-out tasks |
|---|---|---|
| ML10, 400 cloning steps, `train_seeds=10` | 0.69 | 0.00–0.02 |
| ML45, 400 cloning steps | 0.57 | 0.12 (door-lock 0.44, door-unlock 0.20) |
| ML45, 800 cloning steps | 0.73 | 0.06 |
| **ML10, object + goal in text, camera axes, text history, 400 cloning steps** | **0.89** | **0.34** (sweep-into 1.0, drawer-open 0.41, shelf-place 0.30) |
| **ML45, the same** | **0.78** | **0.30** (door-unlock 0.80, door-lock 0.56) |
| ML10, object in text only (no goal), same otherwise | 0.74 | 0.17 |
| ML10, goal once in text + text history, 400 cloning steps | 0.70 | 0.22 (door-close 0.81, sweep-into 0.20) |
| ML10, text history without the goal, 400 cloning steps | 0.66 | 0.01 |
| ML10, policy states the goal itself (`compact_rel_locate`), one frame / text history | 0.65 / 0.69 | 0.03 / 0.01 (goal error 31 / 26 cm; training tasks 3.4 / 1.3 cm) |
| ML10, RL only with reasoning, step 30 / 40 | 0.07 / 0.10 (drawer-close 0.93 / 1.00) | 0.12 / 0.01 (door-close 0.52 / 0.04) |

## Suggested next steps

1. **Read "What would improve held-out tasks?" in the PDF first.** Diagnosis: imitation learns to replay, task by task
   (motions and perception), as π₀.₅ does in PEAR's LIBERO-Pro comparison (0.75% on unseen tasks vs PEAR's 57.4%).
   The route that transfers is PEAR's: RL only, from a base model that can reason. At our scale it needed, all generic:
   camera-aligned axes (`action_frame=camera`), the scene's conventions stated (`scene_notes`), the text history
   (`max_frames=null max_images=1`) and the task's object relative to the hand (`object_text`), with a short reason
   before each move (`compact_rel_reason`, 256 tokens). Push it: run the `metaworld-rlobj-q35-9b-*` settings longer
   (they were at step 30 of 60 at handoff), with 16 groups per step, on ML45 (the end goal), and from a larger base
   (Qwen3.5-35B-A3B was the best zero-shot short reasoner but does not fit a 48 GB trainer GPU; use 80 GB GPUs or
   quantized LoRA). Long native thinking finishes too rarely and costs too much per RL step at this scale.
2. **Make the RL-reasoning transfer stick.** It appeared (door-close 0.52 at step 30) and vanished by step 40 as RL
   specialized the motion to the training tasks. It is cheap to rerun: no cloning, ~30–60 RL steps on ML10 (~4–8 h;
   `compact_rel_reason`, `lr=1e-5`, `temperature=1.0`, evals every 5 steps with the larger eval sets). Try a lower lr, a
   broader task mix (ML45), and selecting checkpoints on held-out performance.
3. **Combine skill and reasoning.** Start RL *with* `compact_rel_reason` from the **answer-only** clone (motor skill from
   cloning), not from scratch, and check whether held-out tasks rise while training tasks stay near 0.69. The first
   cloning-with-reasons attempt lost precise manipulation (pick-place 0.73 → 0.13), so watch both.
4. **ML45 with RL-learned reasoning.** 45 training tasks gave cloning its only held-out transfer; see whether RL
   reasoning adds to it.
5. **Bigger, pooled evals** for every claim (`++eval_sets.*.episodes`, eval every 10 steps).

## Keeping the results current

- **Plan progress report:** text in `reports/plan_report.tex` (structured like `docs/research_plan.md`); the round-2 RL
  curves, checkpoint tables and the numbers the text quotes are generated by `scripts/make_plan_report.py` from
  `reports/data/plan/*.json`. `uv run scripts/make_plan_report.py` rebuilds offline; `--fetch --runs_uri <the RL job's
  s3 prefix>` (or `$PLAN_RUNS_URI`) refreshes the cache first, and evaluations that have not landed show as "pending".
- **PDF:** text in `reports/vlmrl_results.tex`, runs in the `RUNS` table of `scripts/make_results_pdf.py`.
  - A `"group:<wandb group>"` entry picks that group's newest run, so a run can be registered before it starts.
  - `uv run scripts/make_results_pdf.py` rebuilds from the cache, offline. This needs pdflatex; matplotlib comes from
    `uv`'s throwaway environment.
  - `--fetch --entity <you> --metaworld_project <project>` refreshes from your wandb. It reads the runs it can, keeps the
    cached copies of the rest (ours), and so mixes yours with ours.
- **wandb report:** `scripts/make_project_report.py` builds our report from our runs (the groups in its tables, each
  pinned to its longest run; `--check` prints what each panel shows, `--draft` saves a new unpublished copy to review).
  The text lives in `scripts/report_notes/*.md`; update it with the PDF. With another entity it creates a new report
  (`--entity <you> --project <project>`); swap in your own groups first.
