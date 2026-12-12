# door-open v02 (execution/budget: v00 6/10 spent 110-180 steps on a blocked descent in front of the handle and then
# pulled in short chords; v01's short servo pulls were too weak and slow, 0/10). Approach from above-front, go straight
# onto the handle, grip, and pull with one long move toward the goal (the controller keeps pushing while the door
# resists), then finish with re-anchored pulls if time remains.
obs = get_observation()
h, g = obs.object, obs.goal
open_gripper()
move_to(Vec3((h.x, h.y - 8, h.z + 8)))
r_in = move_to(h)
close_gripper()
r_pull = move_to(g)
for i in range(10):
    o = get_observation()
    d = o.goal - o.object
    if d.norm() < 1.5 or o.steps_left < 8:
        break
    move_to(o.object + d * (min(10.0, d.norm() + 3) / d.norm()))
final = get_observation()
result = {"approach": r_in.status, "pull": r_pull.status, "handle_end": final.object, "goal": g,
          "err": final.object.dist(g), "steps": final.steps_used}
