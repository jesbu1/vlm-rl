# sweep-into: sweep the puck to the goal.
# The object is the puck on the table, the goal is the target spot (possibly a hole) on the table. Following the
# library's advice, a graspable puck is carried rather than pushed: pick it up, carry it over the goal, lower it onto
# the goal and let go (it drops in if the goal is a hole). If the grasp or the drop misses, push it there instead.
import math

o = get_observation()
puck, goal = o.object, o.goal
top = max(puck.z, goal.z) + 8.0

offset = pick_up(puck, lift_by=top - puck.z)
carried = is_holding()
if carried:
    carry_to(Vec3((goal.x, goal.y, top)), offset)
    carry_to(goal, offset)
    open_gripper()
    move_by((0, 0, 6))

o = get_observation()
pushed = False
if o.steps_left > 60 and o.object.dist(goal) > 2.0:
    close_gripper()
    p = o.object
    push_to(p, goal, standoff=7.0, overshoot=1.0, height=p.z)
    pushed = True

o = get_observation()
print(f"puck {o.object} goal {goal} dist {o.object.dist(goal):.1f} carried {carried} pushed {pushed}")
result = {"dist_to_goal": o.object.dist(goal), "carried": carried, "pushed": pushed, "steps_used": o.steps_used}
