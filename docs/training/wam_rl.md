# VLM-RL through a world(-action) model

`env=metaworld_wam` (`vlmrl/envs/metaworld_wam.py`) runs Metaworld VLM-RL with each move executed by a
world(-action) model (WAM) instead of the simulator. The VLM's prompts and action space are unchanged: the 224 crop of
the corner camera and turn-level hand moves in cm (use `action_frame=camera`).

## Start states

| `env_kwargs.start` | Episodes start from |
|---|---|
| `live` (online) | a reset of the real simulator: its first frame, hand state, object / goal offsets and the scripted expert's move there; the rollout then continues in the WAM |
| `offline` | recorded frames: `dataset_loader: "module:fn"` returns a list of records (`image`, `state`, `env_name`, optional `object_offset`, `goal_offset`, `instruction`, `ref_action` = the recorded expert action, `split`) |

## Rewards for imagined rollouts

| `reward` | Signal |
|---|---|
| `pref_wam_obj` | `pref_mw_obj` from the WAM's own predictions: valid reply, then success (the WAM's success head), then the predicted task object at least 1 cm closer to the goal (the start state's goal offset, dead-reckoned with the hand), then the higher success probability |
| `success` | the WAM's success head alone |
| `pref_vlm_judge` | a VLM compares the final imagined frames of every pair in a GRPO group ("which attempt is closer to completing the task?"), both orders, win rates as scores. It runs on the trainer's rollout server with the base model (adapters off); `pref_vlm_judge_policy` uses the policy being trained |
| `action_align` | per move, `exp(-d^2 / 2 sigma^2)` of the distance to a reference action at that state (both shortened to the 10 cm the controller executes), plus agreement of the grip; an invalid reply scores 0. References: the WAM's action head (`predict_action`) at imagined states, the recorded expert action at dataset states, the scripted expert in the simulator (`env_kwargs.ref_actions=true` with `env=metaworld`) |
| combinations | e.g. `pref_vlm_judge+0.5*action_align` |

`action_align` and `pref_vlm_judge` also work with the plain simulator (`env=metaworld`), e.g. to compare them with
the ground-truth `pref_mw_obj` reward.

How well each ranks imagined rollouts: `scripts/probe_judge.py` (pairs of recorded episodes of the same task, one
successful and one not, imagined by the WAM from the first frame with the recorded moves; accuracy = how often the
successful one is preferred).

## Evaluation

Keep evaluation in the real simulator: give the eval sets `role: eval`, which makes `metaworld_wam` return the plain
simulator bundle for them.

```yaml
env: metaworld_wam
env_kwargs: {benchmark: ML10, start: live, wam: "vlmrl.envs.metaworld_wam:SimWAM", prompt_style: compact_rel,
             action_frame: camera, object_text: true, goal_text: true}
reward: pref_vlm_judge+0.5*action_align
eval_sets:
  train_tasks: {eval_split: train, role: eval}
  heldout_tasks: {eval_split: test, role: eval}
```

## The WAM interface

A WAM implements the batched `WorldActionModel` protocol of `vlmrl/envs/world_model.py`: `init(start_states)`,
`step(states, actions) -> (next_states, frames, extras)`, `render(states)`, and optionally `predict_action(states)` (its
action head, the `action_align` reference). For Metaworld, `extras` should include `state` (hand xyz cm, gripper
opening), `object_offset`, `goal_offset`, `moved`, and `success` / `done`. `wam: "module:factory"` builds it (called
with `cfg=` the Metaworld config if the factory takes it, plus `wam_kwargs`).

`SimWAM` is the simulator wrapped as a WAM (its action head is the scripted expert): it checks the pipeline end to end
and is the upper bound a learned WAM is compared with.
