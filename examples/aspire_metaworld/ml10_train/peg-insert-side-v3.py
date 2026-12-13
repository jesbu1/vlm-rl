# peg-insert-side v02 (task predicate: in v01 the held peg sat 2-3 cm below the hand, so it met the box face below the
# hole; v01 6/10, v00 8/10). After the grasp, measure the hand-to-peg offset and command the hand so that the *peg*
# follows the path: line up 15 cm out from the hole (along hole -> peg start), then push the peg 3 cm past the hole.
import math
obs = get_observation()
peg, hole = obs.object, obs.goal
open_gripper()
move_to(peg + (0, 0, 10))
r_down = move_to(peg + (0, 0, 1.0))
close_gripper()
lift = move_by((0, 0, hole.z - peg.z + 8))
held = get_observation()
off = held.hand - held.object                     # hand minus object while holding it
dx, dy = peg.x - hole.x, peg.y - hole.y
n = math.sqrt(dx * dx + dy * dy)
ux, uy = dx / n, dy / n
pre = Vec3((hole.x + 15 * ux, hole.y + 15 * uy, hole.z))
move_to(pre + off + (0, 0, 6))
move_to(pre + off)
r_in = move_to(Vec3((hole.x - 3 * ux, hole.y - 3 * uy, hole.z)) + off)
final = get_observation()
result = {"down": r_down.status, "offset": off, "insert": r_in.status, "peg_minus_hole": final.object - hole,
          "steps": final.steps_used}
