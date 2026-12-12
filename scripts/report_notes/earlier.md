Steps on the way to the current recipe, kept for reference (all after the bug fixes; details in the PDF).
* **Image-only clones** fit the training tasks (ML10 0.69 after 400 cloning steps, ML45 0.73 after 800) but do not transfer: they
  replay motions task by task, and the held-out tasks need motions no training task shows.
* **The goal once in text + the text history** first moved ML10's held-out tasks (0.02 → 0.22, mostly door-close); the
  history without the goal transfers nothing (0.01).
* **Stating the goal itself** (cloned from the true offset): 1–3 cm on training tasks, 26–31 cm off on held-out ones.
* **RL alone** (no cloning) learns drawer-close and a little reach on ML10 (~0.10), with 16 or 32 groups per step.
* **Reasoning learned by RL from the base model** solved the held-out door-close at 0.52 at step 30, then lost it.
* **Single tasks (ML1):** reach is learned by RL alone (Qwen3.5-4B: held-out positions 0 → 0.94); push needs cloning
  first, and the controller gain had to drop to 0.5 (at 1.0 even the scripted expert succeeded 0.63 of the time).
  RL refines a good clone; it does not add generalization to new positions.
