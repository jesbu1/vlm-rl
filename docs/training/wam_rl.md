# VLM-RL through a world(-action) model

`env=metaworld_wam` (`vlmrl/envs/metaworld_wam.py`) runs Metaworld VLM-RL with each move executed by a
world(-action) model (WAM) instead of the simulator. The VLM's prompts and action space are unchanged: the 224 crop of
the corner camera and turn-level hand moves in cm (use `action_frame=camera`). Evaluation stays in the real simulator.

The WAM is either the learned one ([Metaworld WAM](../wam.md), `wam: "vlmrl.wam.adapter:make_wam"`) or `SimWAM`, the
simulator wrapped as a WAM (a perfect world model whose action head is the scripted expert), which checks the pipeline
end to end and is the upper bound a learned WAM is compared with.

## Start states

| `env_kwargs.start` | Episodes start from |
|---|---|
| `live` (online) | a reset of the real simulator: its first frame, hand state, object / goal offsets and the scripted expert's move there; the rollout then continues in the WAM |
| `offline` | recorded frames, no simulator during training: `dataset_loader: "module:fn"` returns a list of records (`image`, `state`, `env_name`, optional `object_offset`, `goal_offset`, `instruction`, `ref_action` = the recorded expert action, `split`). For the learned WAM's episode shards: `dataset_loader: "vlmrl.wam.data:offline_records"`, `dataset_kwargs: {paths: "<dir>/ML10_train_*.npz", rows: all}` (`rows: all` = every recorded step with a move after it, `first` = episode starts only) |

Checkpoints and dataset paths may be local or `s3://` URIs (an object, a prefix, or a glob over object names); they are
fetched once with the AWS CLI into `~/.cache/vlmrl/s3` (`VLMRL_S3_CACHE`) by `vlmrl/remote.py::local_copy`.

## Rewards for imagined rollouts

| `reward` | Signal |
|---|---|
| `pref_wam_obj` | **recommended.** `pref_mw_obj` from the WAM's own predictions: valid reply, then success (the WAM's success head), then the predicted task object at least 1 cm closer to the goal (the start state's goal offset, dead-reckoned with the hand), then the higher success probability |
| `success` | the WAM's success head alone |
| `pref_vlm_judge` | a VLM compares the final imagined frames of every pair in a GRPO group ("which attempt is closer to completing the task?"), both orders, win rates as scores. It runs on the trainer's rollout server with the base model (adapters off); `pref_vlm_judge_policy` uses the policy being trained |
| `action_align` | per move, `exp(-d^2 / 2 sigma^2)` of the distance to a reference action at that state (both shortened to the 10 cm the controller executes), plus agreement of the grip; an invalid reply scores 0. References: at the start state, the start state's own `ref_action` (the recorded expert move offline, the scripted expert's online); at imagined states, the WAM's action head (`predict_action`); in the simulator, the scripted expert (`env_kwargs.ref_actions=true` with `env=metaworld`) |
| combinations | e.g. `pref_wam_obj+0.5*action_align` |

`action_align` and `pref_vlm_judge` also work with the plain simulator (`env=metaworld`), e.g. to compare them with
the ground-truth `pref_mw_obj` reward.

**How well each ranks imagined rollouts.** `scripts/probe_judge.py`: pairs of recorded episodes of the same ML10
training task, one successful and one not, ranked in both orders on the recorded final frames and on what the ML10 WAM
imagines from the first frame with the same moves. Accuracy is how often the successful episode wins (a tie counts
half); results in `reports/data/reward_probes.json`.

| Reward | Real episodes | Imagined by the WAM |
|---|---|---|
| `pref_vlm_judge`, Qwen3.5-4B | 0.66 | 0.55 |
| the same, thinking first | 0.69 | 0.63 |
| `success` (the WAM's success head) | – | 0.85 |
| object-to-goal distance alone (true / predicted state) | 0.93 | 0.89 |
| `pref_wam_obj` | – | **0.92** |

The 4B judge is near chance on imagined frames (and answers the same letter for both orders in 41–44% of pairs): the
blurred final frames rarely show whether the task finished. `pref_wam_obj`'s weak tasks are reach (the object is not
what moves) and door-open (the door's motion is poorly imagined).

## Short horizons and keeping the WAM honest

* **One move per imagined episode** (`env_kwargs.max_turns=1` with `start: offline`): every training episode starts at
  a recorded state, the policy makes one move, the WAM imagines one step, and the reward scores that outcome. Long
  imagined rollouts compound the WAM's errors; one step does not. Give the eval sets their own `max_turns` (e.g.
  `++eval_sets.train_tasks.max_turns=15`) so evaluation in the simulator keeps full episodes, and use more groups per
  step (episodes are short).
* **Refreshing the WAM on real episodes** (`wam_refresh_sets=[train_tasks]`): after each eval, the WAM is fine-tuned on
  the current policy's real episodes from those eval sets (training tasks only; held-out sets are refused), mixed with
  replay shards (`wam_kwargs.replay`), for `wam_kwargs.refresh_steps` steps (`MetaWorldWAM.update`; `restore` on resume).
  This targets the WAM's optimism where the policy goes: through an unrefreshed ML10 WAM, rollouts were imagined as
  successes 94–99% of the time while the simulator measured about 89%.

## Results (ML10 unless noted)

From the object-and-goal clone (0.89 / 0.33–0.39 training / held-out), mean of the last three evals in the simulator,
converged by the plateau rule (PDF section "A world-action model for Metaworld"):

| Run | Last |
|---|---|
| simulator, `pref_mw_obj` (reference) | 0.99 / 0.38 |
| online, `pref_wam_obj` | 0.91 / **0.40** |
| online, `pref_wam_obj`, `wam_refresh_sets=[train_tasks]` | 0.90 / 0.35 |
| online / offline, `action_align` | 0.87 / 0.32, 0.87 / 0.29 |
| offline, `pref_wam_obj` | 0.86 / 0.37 |
| one move (`max_turns=1`), `pref_wam_obj` | 0.24 / 0.23 (collapsed: skips grasps) |
| one move, `action_align` | 0.87 / 0.33 |
| one move, `pref_wam_value` (10-task WAM with a value head) | 0.85 / 0.15 |
| ML45, online, `pref_wam_obj` (simulator 0.86 / 0.41) | 0.82 / **0.41** (from 0.78 / 0.31) |
| 45-class WAM ([docs/wam.md](../wam.md)), online, `pref_wam_obj` | 0.91 / 0.32 |
| 45-class WAM, one move, `pref_wam_value` | 0.87 / 0.36 |

Held-out tasks reach the simulator's level through the WAM, not beyond it. One-move episodes need a long-horizon
score (the value head); a value learned from ten tasks pulls held-out tasks down, one learned from 45 classes does not,
but more WAM data raises no run's held-out success, since the policy still trains only on the ten training tasks.

## Evaluation

Keep evaluation in the real simulator: give the eval sets `role: eval`, which makes `metaworld_wam` return the plain
simulator bundle for them.

## Running it

`configs/sweeps/metaworld_wam_rl.yaml` is the ML10 sweep: {`live`, `offline`} × {`pref_wam_obj`, `success`,
`action_align`, `pref_vlm_judge`} from the object-and-goal clone, with the settings of the simulator RL run from that
clone (lr 2e-6, `traj_mean`, temperature 1.0), so the two differ only in what executes and scores the moves. Its
inputs are given at submit time (the repo is public: no bucket names in it):

```bash
python scripts/sweep.py configs/sweeps/metaworld_wam_rl.yaml --only 'start=live__reward=pref_wam_obj$' \
    --set "init_adapter='<the clone's ckpt_bc>'" \
    --set "+env_kwargs.wam_kwargs={checkpoint:'<ML10 wam.pt>',sample_steps:10,policy_steps:10}" \
    --set "+env_kwargs.dataset_kwargs={paths:'<dir>/ML10_train_*.npz',rows:all}"
```

The same `--only` / `--set` flags work with `scripts/batch_submit.py` (2 GPUs per run: trainer + vLLM; the WAM runs on
the trainer's GPU). One RL step (16 groups of 8 episodes) takes 7–10 minutes on an L40S lane, about 15 on an A6000.
The WAM's inference at 10 DDIM steps is a small part of that.

A minimal config (SimWAM, no inputs needed):

```yaml
env: metaworld_wam
env_kwargs: {benchmark: ML10, start: live, wam: "vlmrl.envs.metaworld_wam:SimWAM", prompt_style: compact_rel,
             action_frame: camera, object_text: true, goal_text: true}
reward: pref_mw_obj          # SimWAM reports the simulator's own progress fields
eval_sets:
  train_tasks: {eval_split: train, role: eval}
  heldout_tasks: {eval_split: test, role: eval}
```

Results so far: PDF section "A world-action model for Metaworld" (`reports/vlmrl_results.pdf`).

## The WAM interface

A WAM implements the batched `WorldActionModel` protocol of `vlmrl/envs/world_model.py`: `init(start_states)`,
`step(states, actions) -> (next_states, frames, extras)`, `render(states)`, and optionally `predict_action(states)` (its
action head, the `action_align` reference). For Metaworld, `extras` should include `state` (hand xyz cm, gripper
opening), `object_offset`, `goal_offset`, `moved`, and `success` (a bool) / `done`; `success_prob` feeds
`pref_wam_obj`. `wam: "module:factory"` builds it (called with `cfg=` the Metaworld config if the factory takes it,
plus `wam_kwargs`).
