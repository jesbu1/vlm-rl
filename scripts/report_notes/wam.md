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
| Qwen3.5-4B judging the final frames (`pref_vlm_judge`) | 0.66 | 0.55 |
| the same, thinking first | 0.69 | 0.63 |
| the WAM's success head | – | 0.85 |
| `pref_wam_obj`: success head, then predicted object-to-goal distance, then success probability | – | **0.92** |

**VLM-RL through the WAM** (ML10): every training move is executed by the WAM; evals stay in the simulator. All runs
start from the object-and-goal clone (0.89 / 0.34) with the settings of the simulator run from it (shown for
comparison). Episodes start from real resets of the simulator (*online*) or from recorded expert episodes (*offline*,
no simulator during training). "Rollout success" here is the WAM's own judgement.
