# sweep: sweep the puck (a small cube) to the goal (at the table's edge). v00: grasp the cube and carry it low to the goal.
obs = get_observation()
c, g = obs.object, obs.goal
open_gripper()
move_to(c + (0, 0, 10))
r_down = move_to(c + (0, 0, 0.5))
close_gripper()
move_by((0, 0, 3))
r = move_to(Vec3((g.x, g.y, c.z + 3)))
final = get_observation()
result = {"down": r_down.status, "obj_end": final.object, "goal": g, "err": final.object.dist(g)}
