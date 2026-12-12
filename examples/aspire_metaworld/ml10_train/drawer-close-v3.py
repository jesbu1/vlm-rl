# drawer-close: push the drawer closed. The goal is where the drawer must end up, so the push direction is from the
# handle toward the goal (horizontally). v00: stand off on the near side of the handle, then push through to the goal.
import math
obs = get_observation()
h, g = obs.object, obs.goal
dx, dy = g.x - h.x, g.y - h.y
n = math.sqrt(dx * dx + dy * dy)
ux, uy = dx / n, dy / n
start = Vec3((h.x - 8 * ux, h.y - 8 * uy, h.z))
move_to(start + (0, 0, 10))
move_to(start)
r = move_to(Vec3((g.x + 2 * ux, g.y + 2 * uy, h.z)))
final = get_observation()
result = {"push": r.status, "handle_end": final.object, "goal": g}
