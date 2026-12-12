# lever-pull: pull the lever up.
# The object is the lever's tip, the goal is where the tip is with the lever pulled up. The lever swings in the
# vertical plane through tip and goal and ends pointing up, so the pivot is directly below the goal, as far from the
# goal as from the tip; e points horizontally from the pivot out to the tip's free end. The hand hangs from above, so
# it cannot get under the lever arm: it goes down just beyond the tip's free end, rises until it lifts the tip, then
# keeps that position relative to the tip while the tip is stepped along its arc, which pushes the lever up and over.
import math

o = get_observation()
tip0, goal = o.object, o.goal
e = unit_xy(tip0 - goal)
h = math.sqrt((tip0.x - goal.x) ** 2 + (tip0.y - goal.y) ** 2)
v = goal.z - tip0.z
zp = (goal.z * goal.z - tip0.z * tip0.z - h * h) / (2 * v) if v > 1 else tip0.z
pivot = Vec3((goal.x, goal.y, zp))
radius = max(goal.z - zp if v > 1 else h, 5.0)
end = math.pi / 2 + 0.2  # a little past straight up


def angle(p):
    d = p - pivot
    return math.atan2(d.z, d.x * e.x + d.y * e.y)


def tip_at(phi):
    return pivot + e * (radius * math.cos(phi)) + (0, 0, radius * math.sin(phi))


def outward(p, tip):
    d = p - tip
    return d.x * e.x + d.y * e.y


def lift_from_below(c, depth=10.0):
    """Hand c cm beyond the tip's free end and depth cm below it (reached around the tip), then up until the tip moves."""
    o = get_observation()
    tip = o.object
    far = tip + e * 14
    if outward(o.hand, tip) < 10:
        move_to(Vec3((far.x, far.y, o.hand.z)))  # out past the tip at the current height
    move_to(Vec3((far.x, far.y, tip.z - depth)))
    move_to(tip + e * c - (0, 0, depth))
    ref = get_observation().object
    for i in range(int((depth + 6) / 2.5)):
        move_by((0, 0, 2.5))
        if get_observation().object.dist(ref) > 0.7:
            return True
    return False


def push_along_arc(step=0.3):
    """Move the hand with the tip's next step along the arc (step rad ahead), keeping the contact offset."""
    o = get_observation()
    offset = o.hand - o.object
    stalls = 0
    for i in range(16):
        o = get_observation()
        phi = angle(o.object)
        if phi > end - 0.05 or o.steps_left < 10:
            break
        nxt = min(phi + step, end)
        move_to(o.object + (tip_at(nxt) - tip_at(phi)) + offset)
        if angle(get_observation().object) < phi + 0.04:
            stalls += 1
            if stalls >= 2:
                break
        else:
            stalls = 0
    return angle(get_observation().object)


open_gripper()
cs = [5.5, 3.0, 1.0]  # how far beyond the tip the hand rises: further in each time it rises past without contact
k = 0
log = []
for attempt in range(5):
    if get_observation().steps_left < 60:
        break
    c = cs[min(k, 2)]
    moved = lift_from_below(c)
    if moved:
        phi = push_along_arc()
    else:
        k += 1
        phi = angle(get_observation().object)
    log.append({"c": c, "lifted": moved, "deg": int(math.degrees(phi))})

o = get_observation()
print(f"tip {o.object} goal {goal} pivot {pivot} r {radius:.1f} log {log}")
result = {"dist_to_goal": o.object.dist(goal), "angle_deg": int(math.degrees(angle(o.object))), "log": log}
