# Research plan: a reasoning VLM steering a world-action model

Progress: `reports/plan_report.pdf` (each claim's status and the numbers that decide it, stage by stage; rebuilt by
`scripts/make_plan_report.py`).

**Goal.** The best open-source manipulation policy, by hierarchy: a VLM that reasons (in words, interleaved with its
commands) steers a strong data-driven low-level policy, a **world-action model (WAM)** trained on demonstrations. The
VLM is post-trained with RL **offline, inside that same WAM**: the VLM issues a command, the WAM's policy turns it into
actions, the WAM imagines the outcome, and the WAM's own heads score it. The deployed system is the same command →
WAM-policy path.

**Why this should work.**

- **The WAM is the same in training and at test time.** RL in imagination teaches the VLM to steer the very policy it
  will run, from real observations, so it should transfer to the real world better than sim-to-real, where the
  training environment is not the deployment one.
- **What is hard to simulate can live in the world model:** contact-rich, deformable or poorly modelled physics,
  learned from data rather than hand-built.
- **Steering a WAM may be the faster route to dexterity** than a VLM emitting raw action tokens or a learned set of
  discrete action tokens; such tokens can also be tied into the WAM as steering inputs.
- **RL-trained reasoning** is expected to make the whole system generalize much better, so every stage encourages it.

## What has to be true

| # | Claim | Evidence so far |
|---|---|---|
| 1 | One model is both a strong steerable policy and a faithful imaginer of its own steered execution | Not yet. Flex-π steers well (trust region) but cannot imagine its own steered execution: command conditioning moves the imagined hand on training states only (0.62–0.68, bar 0.8), not on held-out ones. Cosmos3-Edge zero-shot imagines only the wrist camera's motion (0.74–0.75; 648 branches). Our native WAM, given the real chunks, tells contact outcomes apart (0.85 held out), but not in its closed loop (~0.61), and its steered policy fails task success (waypoints ≤ 0.65 vs 0.9, 20 episodes) |
| 2 | RL inside it improves the real policy instead of exploiting the model | Metaworld: matches the simulator on held-out tasks (0.40 vs 0.38); LIBERO: one-move episodes flat or collapsing, a 4-move value-first run exploited the value head |
| 3 | The reward from the WAM's heads holds out of distribution and resists gaming | a value head trained on 45 Metaworld classes ranks moves of unseen tasks 0.78; VLM judges are near chance on imagined frames |
| 4 | RL-trained reasoning generalizes | Metaworld, RL from a base model with short reasons: held-out 0.11 → 0.30. LIBERO, not yet shown: cloned templated motion reasoning hurts steering (main set 0.16–0.34 vs answer-only 0.60–0.67, 192 episodes), because rationales learned from successes claim a hold in ~40% of turns with nothing held; next, reasoning only at decision points, then RL |
| 5 | A compact steering interface is expressive enough | x / y / z + grip fails on drawers and the stove with every command-following executor so far; and it still leans on privileged object positions in the text: image-only LIBERO clones fail (0.00–0.05 on 192 episodes), also when they point at the target first |

## Stages, exit tests and fallbacks

### Stage 0: the WAM we deploy

Two tracks in parallel, our own WAM (`vlmrl/wam` on native 20 Hz action chunks, human demonstrations plus
counterfactual data) and Flex-π fine-tuned for command-conditioned imagination; NVIDIA Cosmos3-Edge if Flex-π fails.

- **Go / no-go 1, the steered policy:** demonstration waypoints ≥ 0.9 in distribution; LIBERO-PRO position swaps
  ≥ 0.7 (Flex-π `trust`'s level); median reach error ≤ 3 cm; the unsteered policy at least its data's level.
- **Go / no-go 2, imagination of its own steered execution** (training, held-out and LIBERO-PRO states): the imagined
  outcome is closer to its own command's real outcome than to other commands' in ≥ 0.8 of cases; imagined end positions
  within ~3 cm (hand) / 4 cm (object) of the real ones; its reward ranks moves ≥ 0.7 against "the expert finishes;
  success, then fewer moves".
- **Fallback that keeps RL moving:** Flex-π `trust` executes and our WAM, trained on Flex-π's own trust-steered
  outcomes, imagines (one shared command interface).
- **In progress:** our WAM's steered execution may be distilled from Flex-π `trust` (its 24,000 trust branches as
  steered-policy labels), so that one model executes like `trust` and imagines its own execution.

### Stage 1: RL inside the WAM improves the real policy

1. **Upper bound first:** the identical RL loop with the simulator standing in for a perfect WAM (same VLM, commands
   and steered executor), to separate reward / horizon / RL problems from WAM errors.
2. **RL in imagination:** 3–5 imagined moves per episode; reward = success, then value, then geometry; guards against
   exploitation: a KL penalty to the clone or a low learning rate, a penalty on imagination disagreement, and the
   imagined-vs-real gap logged at every evaluation.
3. **Dyna refresh:** periodically fine-tune the WAM on the deployed policy's real episodes.

**Exit test:** beats the clone on held-out tasks, LIBERO-PRO and LIBERO-PLUS by ≥ 0.05 (192 + 96 evaluation
episodes) and is within noise of the simulator upper bound in distribution.

### Stage 2: does RL in imagination transfer better than sim-to-real? (the core experiment)

A target domain **R** stands in for the real world: LIBERO rendered with a fixed visual shift (camera pose,
lighting, background and textures), generic and built by us, distinct from LIBERO-PLUS's perturbations, so that
LIBERO-PLUS stays a zero-shot test. R is known only through its data (demonstrations replayed in R, play); its
simulator is used only as the robot for evaluation. The training simulator **S** is standard LIBERO.

| Arm | VLM RL happens in | Executes at test time | Role |
|---|---|---|---|
| A: sim-to-real | the simulator S (low-level policy trained on S data) | in R | the baseline to beat |
| B: ours | the WAM trained on R data, in imagination | the same WAM, in R | the claim |
| C: clone, no RL | – | the WAM, in R | floor |
| D: RL in R's simulator | R directly | the WAM, in R | upper bound (impossible on a real robot) |

Same tasks, the same starting clone and the same data budget in every arm; held-out tasks zero-shot. **The claim
holds if B beats A and approaches D.**

- **Phase 1: visual gap only** (demonstrations replay unchanged in R), to get a signal.
- **Phase 2: add a generic physics gap** (object mass, friction, damping) as the stand-in for "hard to simulate"; R's
  data then comes from executions in R (for example the steered WAM or Flex-π `trust` following demonstration
  waypoints, successes kept), as teleoperation would on a robot.
- **Reasoning arms** in every arm: answer only, a reason before every move, and Ora-style think-when-needed, each
  cloned from templated rationales and then RL-trained; reasoning rate and length are logged against out-of-
  distribution success.

### Stage 3: the steering interface, and steering vs action tokens

- **Interfaces into the WAM:** x / y / z + grip; a 2D image point or box (VLM-native grounding); discrete codes
  learned from demonstrations (where Ora-BF16's ~4,096 action tokens can be re-purposed); language sub-goals. Add an
  orientation / approach component if contact tasks still fail.
- **The dexterity comparison:** the same VLM and tasks with (a) a compact command steering the WAM, (b) discrete codes
  the WAM decodes, (c) the VLM emitting raw low-level action tokens itself (VLA-style), on contact-rich tasks; scored by
  success, RL sample efficiency and latency.
- **Each interface is scored by** an oracle ceiling (best success with ideal commands derived from demonstrations),
  how well RL learns through it, and out-of-distribution success.

### Stage 4: scale and benchmark

- **Benchmarks:** LIBERO (+ PRO, PLUS, libero_10), then RoboCasa or SimplerEnv; then a real Franka with a WAM trained on
  DROID (Cosmos3-Edge has DROID checkpoints).
- **Baselines:** Flex-π alone, π0.5, OpenVLA-OFT; the clone; simulator RL (arm A); a frontier model steering the same
  WAM zero-shot (the like-for-like frontier comparison); code-as-policy with a frontier model.

## Evidence from recent work, and what it changes

**π1** (Physical Intelligence, Dec 2026; closed weights) is one action-native model (8B, pre-trained from a text-only
LLM with its own robot-grounded vision encoder) with a generation expert for actions and future video, a value
expert, and multi-level reasoning: task-level reasoning with a plan and object memory every 1–2 s, motion-level
reasoning every ~250 ms ("move the right hand left and down, close it on the frame"), and the action expert
conditioned on the latest motion reasoning. Physical task horizon 6 min 53 s vs 39 s (π0.7), 32 s (GPT-6.2 Astra),
20 s (Fable 5.2); zero-shot unseen embodiments in simulation 70% with thinking vs 5% (π0.7). Ablations (short-horizon
successes / hour, 49.9 for the full model): no reasoning 41.7, no video co-training 44.0, no advantage conditioning
44.8, starting from an off-the-shelf VLM instead of action-native pre-training 36.4 (longer tasks: 9.8 vs 6.5 without
reasoning, 3.4 from the off-the-shelf VLM).

- **Reasoning, including motion-level reasoning, carries generalization**, the premise of our reasoning arms; its
  motion-level reasoning is a language steering interface into an action expert (Stage 3's language option).
- **Action-conditioned video as a training signal:** noisy video tokens attend to the actions (not the reverse) with
  a heavily noise-skewed video schedule, so the model must use the actions to predict the future: a recipe for our
  WAMs' world mode and for the Flex-π fine-tune.
- **Advantage conditioning** (a value and Q expert, the policy conditioned on the advantage quantile) learns from
  suboptimal data and rollouts without imagination: a cheap way to strengthen our WAM's low-level prior from its
  noisy and counterfactual data, complementary to RL in imagination.
- **The single-model counterpoint:** π1 is hierarchical inside one model, not a VLM steering a separate WAM; our
  case must rest on what imagination-RL adds (transfer through the same deployed model, hard-to-simulate physics).

**Flow-reversal steering** (Tang et al. 2026): composite a reference trajectory on the commanded dimensions with the
policy's own sample on the rest, invert to noise with the deterministic sampler, and regenerate. The unmasked
dimensions stay coupled to the prior; strict (exact) reversal tracks the command like inverse kinematics, soft
reversal stays closer to the prior. A direct candidate for our steering blocker (skill lost when following commands).

**Joint goal conditioning and prediction:** one goal frame in the WAM's visual stream that both the future-video
tokens and the action expert attend to, given clean half the time (conditioning) and noised and predicted the other
half. A provided goal then steers the imagined video and the actions coherently: a route to imagination that is
consistent with steered execution, and to goal-image steering by a VLM.

## Fallbacks and kill criteria

| If | Then |
|---|---|
| Neither WAM passes Stage 0 | the pair-of-models fallback, Cosmos3-Edge, or a bigger WAM with more counterfactual data |
| RL exploits the WAM | stronger KL, disagreement penalties, shorter horizons, more real-data refresh |
| Reasoning does not help out of distribution | a larger base model, more task diversity, a larger reasoning budget |
| x / y / z steering caps success | learned codes or orientation commands |
| The Ora-BF16 backbone lags Qwen3.5 | keep Qwen3.5; use Ora only through its interfaces (action tokens as steering codes, grounding). **It lagged** (ML10 held-out at RL step 60: clone 0.22 vs 0.31, reasoning RL 0.18 vs 0.33): Qwen3.5 is kept |

## Protocol

Held-out tasks, LIBERO-PRO and LIBERO-PLUS are evaluated zero-shot (never in any training data, WAM or policy);
promising runs go to the plateau rule (training and held-out 3-eval means no higher than 60 steps earlier + 0.02,
from step 120); numbers are reported with their episode counts.
