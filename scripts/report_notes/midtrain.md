Which mid-training before the usual clone makes the steering VLM steer best and transfer furthest
(`docs/training/midtraining.md`)? Qwen3.5-4B (LoRA) on LIBERO, turn-level moves through the straight-line executor,
the goal objects' offsets in the text. Stage A: 48k samples on the 122 training tasks (never the held-out tasks,
LIBERO-PRO or LIBERO-PLUS), answer only (M1a), with motion rationales (M1), + perception questions (M2), + general
vision-language replay (M3); stage B: the usual clone on the 14 RL tasks. Round 1 used 181 of 185 GPU-hours. Greedy,
zero-shot outside the training tasks; main-set differences under about 0.07 are noise.

| arm | main set (192) | domain R (192) | LIBERO-PLUS (96) |
|---|---|---|---|
| recipe clone (reference) | 0.58 | 0.48 | 0.58 |
| M0-answer (stage B only) | 0.60 | 0.56 | 0.68 |
| **M1a** (stage A answer only, then B) | **0.67** | **0.57** | **0.70** |
| M2 / M3 (stage A with motion, + perception, + replay) | 0.34 / 0.24 | 0.30 / 0.32 | 0.40 / 0.35 |
| M0-motion (stage B only) | 0.16 | 0.14 | 0.19 |
| image only (no object lines), both bases | 0.00–0.04 | 0.02–0.03 | 0.01–0.08 |
| Molmo3-answer (HF generation) | 0.28 | 0.26 | 0.32 |

* **Answer-only mid-training helps** (+0.07 on the main set, from LIBERO-PRO's position swaps and the held-out tasks).
* **Templated motion reasoning hurts**: rationales learned from successful episodes claim a hold in about 40% of the
  turns with nothing held, so missed grasps are narrated as successes and the next move follows. Next: faithful
  recovery relabels and reasoning only at decision points.
* **Perception targets bias yes / no answers to "No."** (RoboSpatial-Home mean 0.31–0.34 vs the base's 0.47); no
  CV-Bench forgetting for any arm.
* **The serving stack is a confounder**: the vLLM nightly costs the recipe clone 0.06 on the main set and 0.16 on
  LIBERO-PLUS (different Gated DeltaNet prefill kernels, prefix caching; greedy vLLM is not batch-invariant: the same
  adapter 0.54 vs 0.49). Proposed pins (`gdn_prefill_backend=triton`, no prefix caching, `VLLM_BATCH_INVARIANT=1`) are
  to be verified in the next round, which awaits approval.
