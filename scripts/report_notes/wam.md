**The model** (`vlmrl/wam`, `docs/wam.md`): a 40M-parameter latent-diffusion world-action model after Cosmo's small WAM.
Given the last frames, the hand state, the object's offset, the last move and the instruction, it predicts the next
frame, state and success for a move, or the move itself (as a policy). One model per benchmark, trained on the scripted
experts with noise and random moves; the ML10 model never sees a held-out task.

| Closed loop in the simulator | Scripted expert | WAM policy |
|---|---|---|
| MT10 (unseen variations) | 0.92 | 0.91 |
| ML10 training / held-out tasks | 0.89 / 0.74 | 0.86 / 0.15 |
| ML45 training / held-out tasks | 0.80 / 0.92 | 0.75 / 0.44 |

**Which reward can score imagined rollouts?** Pairs of recorded ML10 episodes of the same task (one successful, one
not), imagined by the WAM from the first frame with the recorded moves: how often each reward prefers the successful one.

| Reward | Real episodes | Imagined |
|---|---|---|
| VLM judges on the final frames or the episode: ours, RL-VLM-F (two / one stage), D&A (three variants), Qwen3.5 4B / 9B / 27B | 0.50–0.73 | 0.47–0.58 |
| the WAM's success head | – | 0.80 |
| `pref_wam_obj`: success head, then predicted object-to-goal distance, then success probability | – | **0.86** |

(Success-vs-failure pairs; on failure-vs-failure pairs `pref_wam_obj` gets 0.84, the judges at most 0.56.)

**VLM-RL through the WAM**: every training move is executed by the WAM; evals stay in the simulator. All runs start from
the object-and-goal clone with the settings of the simulator run from it (shown for comparison). Episodes start from
real resets of the simulator (*online*) or from recorded expert episodes (*offline*, no simulator during training).
"Rollout success" is the WAM's own judgement. Converged (training / held-out, last three evals):

| Run | Last |
|---|---|
| simulator, `pref_mw_obj` (reference) | 0.99 / 0.38 |
| online, `pref_wam_obj` | 0.91 / **0.40** |
| online, `pref_wam_obj`, WAM refreshed on the policy's real episodes | 0.90 / 0.35 |
| online / offline, `action_align`; offline `pref_wam_obj` | 0.87 / 0.32, 0.87 / 0.29; 0.86 / 0.37 |
| one move per episode, `pref_wam_obj` | 0.24 / 0.23 (collapses: one move of grasping never moves the object) |
| one move, `action_align` / `pref_wam_value` (value head) | 0.87 / 0.33, 0.85 / 0.15 |
| ML45, online `pref_wam_obj` (simulator 0.86 / 0.41) | 0.82 / **0.41** |
| 45-class WAM, online `pref_wam_obj` / one move `pref_wam_value` | 0.91 / 0.32, 0.87 / 0.36 |

Held-out tasks reach the simulator's level through the WAM (ML10 0.40 vs 0.38, ML45 0.41 vs 0.41); the training tasks
do not improve. **A WAM trained on as much as possible** (132M, 45 classes without ML10's five held-out ones, half
task-agnostic play): its rewards transfer to unseen tasks (one-move value ranking on ML10 held-out 0.78 vs 0.59 for the
10-task WAM; success-vs-failure geometry 0.85 vs 0.57–0.69), and one-move `pref_wam_value` through it no longer erodes
held-out (0.36 vs 0.15), but no run raises held-out success: the policy still practises only the ten training tasks,
and the simulator itself gets 0.38 from them.
