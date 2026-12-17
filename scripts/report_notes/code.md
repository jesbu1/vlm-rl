The policy writes one program per episode against a small primitive API for Metaworld (the hand, the task object and
the goal in camera-aligned cm; `move_to` / `move_by` through our controller; open / close), under ASPIRE's program
rules (sandboxed, traced). A frontier coding agent ran ASPIRE's debugging loop on ML10's training tasks only (0.93 → 0.98)
and turned the fixes into a verified skill library (`pick_and_place`, `pull_to`, `push_to`, `press_down`,
`insert_held`, …). Then an open model writes the programs, zero-shot or after RL: one-turn GRPO where the program is the
action and `pref_mw_obj` on its episode is the reward (`env=metaworld_code`).

| Code writer, zero-shot (training / held-out) | Greedy | Sampled (T 1.0) |
|---|---|---|
| Qwen3.5-27B + library | 0.90 / 0.79 | 0.87 / 0.72 |
| Qwen3.5-27B, primitives only | 0.60 / 0.55 | 0.35 / 0.34 |
| Qwen3.5-9B + library | 0.73 / 0.59 | 0.31 / 0.32 |
| Qwen3.5-9B, primitives only | 0.37 / 0.15 | 0.09 / 0.06 |

RL (greedy evals, converged; training / held-out):

| Code writer | Start | Converged |
|---|---|---|
| Qwen3.5-27B + library | 0.88 / 0.79 | 0.96 / 0.79 |
| Qwen3.5-9B + library, lr 1e-5 | 0.74 / 0.51 | 0.94 / 0.57 (held-out peak 0.82 at steps 20–30) |
| the same with a KL penalty of 0.05 / at lr 2e-6 | 0.74 / 0.51 | 0.95 / **0.79**, **0.97 / 0.79** |
| Qwen3.5-9B, primitives only | 0.34 / 0.24 | 0.91 / 0.56 |

At lr 1e-5 the 9B writer's programs specialise to the training tasks and held-out success decays; a KL penalty or a
lower lr keeps it. Lever-pull stays at 0 for every writer. **X-as-Policies** (the reply is a `class Program`, no skill
library, `env=xap_metaworld`): 9B 0.12 / 0.19 → 0.67 / 0.57 (converged), 27B 0.51 / 0.56 → 0.96 / 0.77 at step 270
(stopped on Dec 15, held-out still rising); the writers converge on programs like a hand-written 10-line generic one (grab the object, carry it to the
goal: 0.70 / 0.61). A baseline, not the project's direction: programs get exact positions and closed-loop moves.
