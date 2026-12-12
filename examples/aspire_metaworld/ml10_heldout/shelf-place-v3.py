# shelf-place: pick up the puck and place it on the shelf.
# The object is the puck on the table, the goal is its spot on the shelf, well above the table. A shelf board may sit
# over the goal and side walls beside it, so the puck is not lowered from high above: it is lifted to just over the
# goal's height, brought in front of the shelf on the side the puck starts on (along the main axis of puck - goal, as
# furniture stands square to the camera), slid in horizontally over the goal, then set down and released.
import math

o = get_observation()
puck, goal = o.object, o.goal
d = puck - goal
if abs(d.y) >= abs(d.x):
    a = Vec3((0, 1 if d.y > 0 else -1, 0))  # unit direction from the goal out of the shelf's open side
else:
    a = Vec3((1 if d.x > 0 else -1, 0, 0))
clear = 3.0  # cm the puck is carried above its goal height
level = goal.z + clear

offset = pick_up(puck, lift_by=max(level - puck.z, 8.0))
if not is_holding():
    offset = pick_up(get_observation().object, lift_by=max(level - get_observation().object.z, 8.0))

held = is_holding()
if held:
    carry_to(Vec3((goal.x, goal.y, level)) + a * 15, offset)  # in front of the shelf, at shelf height
    carry_to(Vec3((goal.x, goal.y, level)), offset)  # slide in over the board
    carry_to(goal + (0, 0, 0.5), offset)  # set it down
    open_gripper()
    move_by(a * 8)  # back out without touching it

o = get_observation()
print(f"puck {o.object} goal {goal} dist {o.object.dist(goal):.1f} held {held} entry {a}")
result = {"dist_to_goal": o.object.dist(goal), "held": held, "steps_used": o.steps_used}
