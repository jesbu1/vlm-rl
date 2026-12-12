# drawer-open: pull the drawer open by its handle.
# The object is the handle, the goal is where the handle must end up; a drawer slides horizontally on its rail, so
# the pull runs from the handle toward the goal at the handle's own height (u = out of the cabinet).
import math

o = get_observation()
handle0, goal = o.object, o.goal
target = Vec3((goal.x, goal.y, handle0.z))
u = unit_xy(target - handle0)


def drag(grip):
    """Pull the held handle toward target in long moves, the hand keeping its grip offset; stop if it stays behind."""
    last = get_observation().object
    for i in range(6):
        o = get_observation()
        rest = target - o.object
        flat = Vec3((rest.x, rest.y, 0))
        if flat.norm() < 1.0 or o.steps_left < 10:
            break
        move_to(o.object + grip + unit_xy(flat) * min(12.0, flat.norm() + 2.0))
        now = get_observation().object
        if now.dist(last) < 0.5:
            break
        last = now
    return get_observation().object.dist(target)


# 1) Open fingers straight down around the handle bar (a little below its reported point), close, pull along the rail.
open_gripper()
move_to(handle0 + (0, 0, 10))
move_to(handle0 - (0, 0, 2))
close_gripper()
o = get_observation()
dist = drag(o.hand - o.object)
tried = ["from above"]

# 2) If the handle did not come along: let go, and grip it again coming in from the open side (library pull_to).
if dist > 2.0 and get_observation().steps_left > 80:
    open_gripper()
    move_by((0, 0, 6))
    h = get_observation().object
    dist = pull_to(h, target + u * 1.0, approach=u * 8 + (0, 0, 8))
    tried.append("from the front")

o = get_observation()
print(f"handle {o.object} goal {goal} dist {dist:.1f} tried {tried}")
result = {"dist_to_goal": dist, "tried": tried, "steps_used": o.steps_used}
