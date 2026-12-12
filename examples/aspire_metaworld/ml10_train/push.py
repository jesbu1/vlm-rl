# push: the puck to the goal on the table. v00: grasp the puck and carry it low over the table to the goal.
obs = get_observation()
puck, goal = obs.object, obs.goal
open_gripper()
move_to(puck + (0, 0, 10))
r_down = move_to(puck + (0, 0, 0.5))
close_gripper()
lift = move_by((0, 0, 3))
r_goal = move_to(Vec3((goal.x, goal.y, puck.z + 3)))
final = get_observation()
result = {"down": r_down.status, "lifted_obj_z": lift.object.z, "obj_end": final.object, "goal": goal,
          "err": final.object.dist(goal)}
