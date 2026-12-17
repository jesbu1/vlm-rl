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
Taught to imagine its own `trust` execution of a command (command features, maps or a goal slot; about 240 GPU-hours),
the imagined hand follows the command only on training states and only with a high-noise video schedule (own-closer
0.62–0.68, bar 0.8); on held-out states the command barely changes the loss (gap ≤ 0.5%), and the 5,000-step model
imagines at chance in the simulator (0.44–0.58 over 24–32 moves per split). `trust` stays the controller. For a pair of
models (Flex-π executes, another model imagines) and for distillation: 24,000 `trust` branches from 4,000
demonstration states of libero_spatial / libero_object tasks 0–6, in the native WAM's format.

**NVIDIA Cosmos3-Edge (4B) as the WAM: no-go zero-shot.** Its LIBERO action slot is untrained; through its DROID
Franka domain with a fitted action frame, own-closer over 648 counterfactual branches (training / held-out / LIBERO-PRO
states):

| | training (336) | held out (144) | PRO swaps (168) |
|---|---|---|---|
| wrist view | 0.74 | 0.74 | 0.75 |
| agentview / sideview | 0.53 / 0.52 | 0.54 / 0.55 | 0.55 / 0.58 |
| tracked hand / tracked object | 0.57 / 0.51 | 0.57 / 0.53 | 0.61 / 0.52 |

Only the wrist camera's ego-motion follows the actions; the gripper is not imagined (0.52). Its own DROID data show the
same split. A fine-tune would teach it a new embodiment (NVIDIA's recipe: 16 GPUs); not started.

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

**RL through it does not improve the policy** (Qwen3.5-4B from the clone, GRPO at lr 2e-6; 96 main-set episodes per
evaluation in the simulator). One move per episode: value-first holds the clone (main set 0.63 → 0.66 at the plateau),
object-then-reach collapses (0.68 → 0.16); both stop changing the gripper in imagination. Four imagined moves per
episode exploit the WAM: value-first 0.67 → 0.45 by step 55, object-then-reach 0.69 at step 20 → 0.01–0.05, with the
gripper toggled ever more often. The straight-line WAM line is closed.

**The WAM we deploy** (`vlmrl/wam` on native 20 Hz chunks, agentview + wrist, 3-D hand-target steering, 134M): one
network that is the steered policy and the imaginer of its own steered execution. Go / no-go #1 (the steered policy:
waypoints ≥ 0.9, LIBERO-PRO swaps ≥ 0.7) and #2 (imagination: own-closer ≥ 0.8), all with `trust`-projected steering:

| round (what changed) | #1 waypoints (20 ep.) | #1 unsteered | #1 PRO swaps | #2 contact own-closer, closed loop | #2 given the real chunks |
|---|---|---|---|---|---|
| big_h16 (80k steps; demos, Flex-π traces, branches, play) | 0.50 | 0.50 | 0.2 / 0.4 | 0.56 | – |
| ft_adv_contact (+ advantage conditioning) | **0.65** | 0.20 | 0.20 / 0.30–0.40 | 0.52 / 0.55 | – |
| sf_contact (self-forcing from big_h16) | 0.45 | 0.40 | 0.10 / 0.40 | 0.55 / 0.58 | – |
| cf_contact (+ 17,080 counterfactual moves the WAM executed) | 0.40 | 0.25 | – | 0.56 / 0.66 | 0.77 / **0.85** |
| cf2 (+ Flex-π's 24,000 trust branches) | 0.375 | 0.50 | **0.40 / 0.50** | 0.58 / 0.61 | **0.79 / 0.85** |
| Flex-π `trust` (reference) | 0.95 | 1.00 (alone) | 0.70 / 0.80 | | |

(#2: training / held-out tasks.) Given the real executed chunks the world model now tells the commands' contact
outcomes apart; its own closed loop does not, because the later chunks come from imagined frames. Advantage
conditioning broke the unsteered prior (every chunk became a policy label). Next (running): distil Flex-π's `trust`
execution into the steered policy, then policy self-forcing.
