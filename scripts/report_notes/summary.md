**Goal:** a VLM policy that works on Metaworld **ML10 / ML45** with as little engineering as possible: no per-task code,
held-out tasks zero-shot (no adaptation). The full write-up with every result is `reports/vlmrl_results.pdf` in the
repo; the panels below are live.

**Where things stand** (eval success, training tasks / held-out tasks)

| Policy | ML10 | ML45 |
|---|---|---|
| Scripted experts through our interface (training tasks: the ceiling for cloning) | 0.91 / – | 0.82 / – |
| Qwen3.5-4B clone, image only, then RL | 0.68 / 0.02 | 0.63 / 0.12 |
| **Qwen3.5-4B clone told the object and goal, then RL (best trained policy; converged)** | **0.99 / 0.38** | **0.86 / 0.41** |
| PEAR's 27B checkpoint, untrained (low reasoning effort; 100 + 100 episodes) | 0.24 / 0.37 | 0.43 / 0.34 |
| RL from PEAR (low effort; ML10 converged, ML45 stopped at step 220) | 0.60 / 0.38 | 0.54 / 0.56 |
| RL-from-PEAR checkpoints (ML10 step 100, ML45 step 80), xhigh reasoning at test time | 0.42 / **0.49** | 0.51 / **0.47** |
| The world-action model's own policy (no VLM) | 0.86 / 0.15 | 0.75 / 0.44 |
| RL through the world-action model instead of the simulator (online starts, `pref_wam_obj`; converged) | 0.91 / 0.40 | 0.82 / 0.41 |
| **Code as policy (baseline): Qwen3.5-9B writes one program per episode with a skill library, after RL (lr 2e-6)** | **0.97 / 0.79** | – |
| the same writer zero-shot / Qwen3.5-27B + library zero-shot | 0.73 / 0.59, 0.90 / 0.79 | – |

**What works**
* **Telling the policy where things are.** The task object's position relative to the hand every turn (Metaworld's own
  observation), the goal offset once at the start, camera-aligned axes and the text history. Cloned this way, ML10
  held-out success goes from 0.02 to 0.34 (drawer-open and shelf-place solved for the first time).
* **RL at lr 2e-6 from that clone** raises training and held-out tasks together, to the converged numbers above.
* **Larger models reason their way to held-out tasks.** PEAR's 27B checkpoint (and its base, Qwen3.5-27B) with the same
  interface transfer about as well as our best trained policy without any training; more reasoning at test time adds
  0.10–0.17 on held-out tasks.
* **The reward:** preferences from Metaworld's ground truth, object progress first (`pref_mw_obj`); per-trajectory loss
  weights (`traj_mean`).

* **Code with exact positions and a small skill library** (ASPIRE-style; the library written by a frontier agent from
  the training tasks): held-out success roughly doubles over the per-move policies, and RL trains the code writer in
  tens of steps. Not like for like: programs get exact positions and closed-loop moves.

**What does not**
* Image-only clones replay demonstrated motions and do not transfer to tasks that need a new one.
* RL alone from a 4B model learns one or two ML10 tasks; cloning supplies the motor skills.
* Finding the goal from the image: the policy memorizes each training task's goal and misses held-out ones by ~30 cm.
* Long native thinking on 4B / 9B models: most replies never finish.
* VLM judges (any format, 4B–27B) on imagined frames: at most 0.58 accuracy. A small WAM's motor prior overrides correct
  commands on held-out tasks, with or without the instruction, and when conditioned on targets.

* **A world-action model in place of the simulator** reaches the simulator's held-out level (ML10 0.40 vs 0.38, ML45
  0.41 vs 0.41) with a reward from its own predicted state; a 45-class WAM's rewards transfer to unseen tasks but do
  not raise held-out success further (the policy still trains on the training tasks only).
* **On LIBERO our own turn-level WAM imagines given moves** on unseen tasks and layouts (Flex-π cannot), but RL
  through it does not improve the policy: one move holds the clone (0.63 → 0.66) or collapses (0.68 → 0.16), four
  imagined moves exploit it (the policy toggles the gripper).
* **No WAM yet both steers well and imagines its own steered execution** (the research plan's Stage 0): Flex-π taught
  to imagine its own `trust` execution follows the command on training states only (0.62–0.68, bar 0.8); Cosmos3-Edge
  zero-shot imagines only the wrist camera's motion (0.74–0.75); our native WAM tells contact outcomes apart given the
  real chunks (0.85 held out) but not in its own closed loop (about 0.61), and its steered policy finishes at most 0.65
  of the waypoint episodes (bar 0.9).
* **Templated motion reasoning hurts the LIBERO steering VLM** (main set 0.16–0.34 vs 0.60–0.67 answer only, 192
  episodes): rationales learned from successes claim a hold after missed grasps. Answer-only mid-training on 122 tasks
  helps (0.67 vs 0.60).
* **A robot-pretrained backbone (Ora-BF16) trails Qwen3.5-9B** on ML10 (held-out at RL step 60: 0.22 vs 0.31 from the
  clone, 0.18 vs 0.33 from the base); Qwen3.5 stays.

**Running now:** the deployed LIBERO WAM's next rounds (distilling Flex-π's `trust` execution into its steered policy,
then policy self-forcing). Mid-training's next round (a pinned serving stack, reasoning only at decision points, RL from
the two best clones) awaits approval.
