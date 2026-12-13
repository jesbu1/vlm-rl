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

**VLM-RL through the WAM** (ML10): every training move is executed by the WAM; evals stay in the simulator. All runs
start from the object-and-goal clone (0.89 / 0.34) with the settings of the simulator run from it (shown for
comparison). Episodes start from real resets of the simulator (*online*) or from recorded expert episodes (*offline*,
no simulator during training). "Rollout success" here is the WAM's own judgement. Result: online with `pref_wam_obj`
converged at 0.91 / 0.40 (held-out up from 0.33, as in the simulator run's 0.38, but training tasks barely move); offline
starts and `action_align` change nothing; the VLM judge degrades the policy (stopped).
