# reach: move the hand to the goal position.
obs = get_observation()
r = move_to(obs.goal)
result = {"status": r.status, "hand": r.hand, "goal": obs.goal, "err": r.hand.dist(obs.goal)}
