# window-open: slide the window open. The goal is where the handle must end up; the window slides horizontally, so
# push the handle from its far side toward the goal.
import math
obs = get_observation()
h, g = obs.object, obs.goal
dx, dy = g.x - h.x, g.y - h.y
n = math.sqrt(dx * dx + dy * dy)
ux, uy = dx / n, dy / n
start = Vec3((h.x - 6 * ux, h.y - 6 * uy, h.z))
move_to(start + (0, 0, 8))
move_to(start)
r = move_to(Vec3((g.x + 2 * ux, g.y + 2 * uy, h.z)))
final = get_observation()
result = {"push": r.status, "handle_end": final.object, "goal": g}
