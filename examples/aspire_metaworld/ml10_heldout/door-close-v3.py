# door-close: close the door by pushing it shut.
# The object is the door's handle on the open door, the goal is where the handle is when the door is shut; the handle
# moves on an arc around the hinge. A straight push along the chord handle -> goal, started a few cm behind the
# handle on the open side, stays inside that arc, so the hand keeps pressing on the door until it is shut.
import math


def push_door(standoff):
    """One chord push from standoff cm behind the handle, crossing over high so the hand never sweeps the door."""
    o = get_observation()
    h, g = o.object, o.goal
    u = unit_xy(g - h)
    start = Vec3((h.x, h.y, h.z)) - u * standoff
    top = max(o.hand.z, h.z + 15)
    move_to(Vec3((o.hand.x, o.hand.y, top)))
    move_to(Vec3((start.x, start.y, top)))
    move_to(start)
    return move_to(Vec3((g.x, g.y, h.z)) + u * 3.0)


close_gripper()  # a compact pusher
pushes = 0
for i in range(3):
    o = get_observation()
    if o.steps_left < 40 or o.object.dist(o.goal) < 1.5:
        break
    push_door(8.0 if i == 0 else 6.0)
    pushes += 1

# Last resort: grip the handle and drag it to the goal along the door's arc.
o = get_observation()
if o.object.dist(o.goal) > 3.0 and o.steps_left > 80:
    move_by((0, 0, 8))
    o = get_observation()
    pull_to(o.object, o.goal, approach=unit_xy(o.object - o.goal) * 8 + (0, 0, 8))

o = get_observation()
print(f"handle {o.object} goal {o.goal} dist {o.object.dist(o.goal):.1f} pushes {pushes}")
result = {"dist_to_goal": o.object.dist(o.goal), "pushes": pushes, "steps_used": o.steps_used}
