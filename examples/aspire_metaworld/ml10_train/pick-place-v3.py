# pick-place: pick up the puck and place it at the goal (in the air). v00: grasp, lift, carry to the goal.
obs = get_observation()
puck, goal = obs.object, obs.goal
open_gripper()
move_to(puck + (0, 0, 10))
r_down = move_to(puck + (0, 0, 0.5))
close_gripper()
lift = move_by((0, 0, 10))
r_goal = move_to(goal)
final = get_observation()
result = {"down": r_down.status, "lifted_obj_z": lift.object.z, "obj_end": final.object, "goal": goal,
          "err": final.object.dist(goal)}
