PointMaze (Gymnasium Robotics): a ball in a maze, top-down image; the reply is a move of at most 3 cells. Sparse success
reward only; full fine-tuning.
* **Procedural mazes:** four models learn to navigate rather than memorize layouts: eval success on held-out layouts
  (same size, and larger 15×15) rises about as much as on the 64 training layouts. Learning rates matter by model
  (5e-6 for Qwen3-VL-2B and SmolVLM2-2.2B, 1e-6 for Gemma 4 E2B and MiniCPM-V).
* **Single fixed mazes:** SmolVLM2-500M learns both (0.84 UMaze, 0.89 medium). SmolVLM2-2.2B with the default
  token-mean loss collapses after a few updates (failed episodes carry most tokens, so updates are net negative);
  weighting every trajectory the same (`traj_mean`) fixes it (UMaze 0.97, medium 0.81; + KL 0.05: 0.94).
