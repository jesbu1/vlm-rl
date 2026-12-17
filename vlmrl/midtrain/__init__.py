"""Mid-training the steering VLM before RL (``docs/training/midtraining.md``): simulator-labelled data built from
LIBERO's training tasks (motion-level reasoning, perception targets), general vision-language replay, and the
dataset-SFT corpus the trainer clones from (``TrainConfig.sft``).

* ``tasks``: which tasks and demonstrations may be used (never the held-out tasks, LIBERO-PRO, LIBERO-PLUS or
  demonstrations 45-49);
* ``reasoning``: EgoLAP-style motion rationales from the scene facts;
* ``perception``: points, boxes, relations, the next subgoal and success, as question-answer samples;
* ``corpus``: collected episodes -> per-turn protocol samples and question-answer samples, mixed for the trainer.
"""
