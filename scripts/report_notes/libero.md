**Flex-π** (6B WAM, `flex-pi/flexpi-libero`) as a steerable controller: the VLM's x / y / z + grip moves are inpainted
into its action chunks within a 3 cm trust region. Online VLM-RL in the simulator through it (Qwen3.5-4B from a
demo-waypoint clone, 90 steps; training libero_spatial / libero_object tasks 0–6, held out 7–9; clean final evals,
192 + 96 episodes):

| | train | held out | PRO positions | PRO objects | PRO language | main set | LIBERO-PLUS |
|---|---|---|---|---|---|---|---|
| clone | 0.68 | 0.79 | 0.41 | 0.75 | 0.75 | 0.64 | 0.75 |
| online RL | 0.82 | 0.75 | **0.59** | 0.89 | **0.96** | **0.78** | **0.95** |
| Flex-π alone | **1.00** | **1.00** | 0.07 | **0.96** | 0.93 | 0.71 | 0.94 |

**Flex-π as a world model: no-go.** No visual token attends to its action stream; a LoRA fine-tune for action
conditioning (with counterfactual branches) left the loss identical with a branch's own or another branch's actions.

**Our own WAM** (`vlmrl/wam`, 132M with a value head) trained on 31,000 simulator episodes over 124 LIBERO tasks with
varied moves (expert with noise, counterfactual moves, half play; held-out tasks, LIBERO-PRO and LIBERO-PLUS
excluded), every move executed by the straight-line controller. It imagines the given move (probe: each move run in
the simulator, then the expert finishes; better = succeeds, in fewer moves):

| | training tasks | held-out (unseen) | PRO positions (unseen) |
|---|---|---|---|
| predicted hand closer to its own move's real outcome | 0.99 | 0.99 | 1.00 |
| predicted goal object closer to its own outcome | 0.88 | 0.87 | – |
| value, then object, then reach (`pref_wam_value_reach`) | 0.73 | 0.69 | 0.82 |
| object, then reach (`pref_wam_obj_reach`) | 0.61 | 0.64 | 0.87 |
| `action_align` to the true expert | 0.72 | 0.69 | 0.92 |

One-move offline VLM-RL through it (both rewards; evaluated in the simulator) is running; results will be added here.
