# basketball: pick up the ball and dunk it into the basket (the goal is the hoop). v00: grasp, lift above the hoop,
# move over it, lower and release.
obs = get_observation()
ball, hoop = obs.object, obs.goal
open_gripper()
move_to(ball + (0, 0, 10))
r_down = move_to(ball + (0, 0, 0.5))
close_gripper()
move_by((0, 0, hoop.z - ball.z + 10))
move_to(hoop + (0, 0, 10))
move_to(hoop)
open_gripper()
final = get_observation()
result = {"down": r_down.status, "ball_end": final.object, "hoop": hoop, "err": final.object.dist(hoop)}
