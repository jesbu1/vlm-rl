**Benchmarks.** ML10: 10 training tasks and 5 held-out tasks; ML45: 45 and 5. Each episode is one variation of one task
(object and goal positions), 15 turns, ending early on Metaworld's `success`. Held-out tasks are evaluated zero-shot.

**What the policy sees** (one turn)
* the task instruction and a 224×224 crop of the corner camera (only the latest frame);
* in text: the gripper state, the last move, **the task object's position relative to the hand** (Metaworld's own
  observation) and, at the first turn, **the goal's offset**; earlier turns stay in the context as text;
* axes aligned with the camera: +dx right in the image, +dy away from the camera, +dz up.

**What it does:** replies `{"dx": 3.0, "dy": -2.0, "dz": -1.0, "grip": "open"}`, a hand move in cm (at most 10 per
turn), executed by a waypoint controller (gain 0.5) over up to 40 simulator steps.

**The recipe**
1. **Clone** Metaworld's scripted experts through the same text protocol (400 steps; Qwen3.5-4B, LoRA rank 64 on the MLPs).
2. **RL** (GRPO, 16 groups × 8 rollouts per step, lr 2e-6, temperature 1.0, every trajectory weighted the same).
   Reward `pref_mw_obj`: within a group, rollout *a* beats *b* at the first rule that separates them: valid reply,
   success, the object ended at least 1 cm closer to its goal, Metaworld's dense reward. Win rates are the rewards.
3. Run to convergence: training and held-out evals (3-eval means) no higher than 60 steps earlier.

**Evals:** greedy, every 10 steps, 200 episodes on the training tasks and 100 on the held-out tasks (fewer in older runs).
