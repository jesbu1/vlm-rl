# button-press-topdown: press the button down from the top. The goal is the pressed position (below the button top).
obs = get_observation()
b, g = obs.object, obs.goal
close_gripper()                      # a closed gripper is a compact pusher
move_to(b + (0, 0, 8))
r = move_to(Vec3((b.x, b.y, g.z - 1)))
final = get_observation()
result = {"press": r.status, "button_end": final.object, "goal": g}
