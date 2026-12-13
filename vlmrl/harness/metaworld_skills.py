"""Metaworld skill library for the code-as-policy harness (vlmrl.harness.aspire_metaworld).

Written by the coding agent in ASPIRE's iterative-debugging loop on ML10's ten training tasks (docs/harness/aspire.md):
each function is a pattern from a selected task program, promoted only after a program that uses the function alone
solved its source task again (>= 4 of 5 development variations). "Evidence" is the source task's result on its 35
held-out training variations. The file follows the program rules (only `import math`, no underscore names) and is run
into every program's namespace before the program, so programs call these functions directly; the primitives
(move_to, move_by, open_gripper, close_gripper, get_observation, Vec3) are globals there.

Positions are Vec3 in cm (+x right in the camera image, +y away from the camera, +z up). In every Metaworld task
get_observation().goal is where the task's object must end up (for reach: the hand).
"""
import math


def unit_xy(v):
    """The horizontal direction of v as a unit Vec3 (z = 0); Vec3((0, 0, 0)) if v has no horizontal part."""
    n = math.sqrt(v[0] * v[0] + v[1] * v[1])
    if n < 1e-6:
        return Vec3((0, 0, 0))
    return Vec3((v[0] / n, v[1] / n, 0))


def is_holding(max_gap=6.0):
    """True if the gripper is closed and the task's object is within max_gap cm of the hand (it came along)."""
    o = get_observation()
    return o.gripper_closed and o.hand.dist(o.object) <= max_gap


def pick_up(obj, lift_by=10.0, above=10.0, height=1.0):
    """Grasp the object at obj (get_observation().object) and lift it by lift_by cm.

    Opens the gripper, moves `above` cm over the object, lowers the hand to `height` cm above the object's position
    (lower presses into the table: a slow, blocked descent), closes, lifts. Returns the hand-minus-object offset while
    holding it (pass it to carry_to): a held object hangs ~2 cm below the hand, and a long one (a peg) can tilt.
    About 100-130 simulator steps for a 10 cm lift. Check is_holding() if the rest depends on it.
    Evidence: push 35/35, pick-place 35/35, sweep 35/35, basketball 35/35, peg-insert-side 30/35 (with insert_held).
    """
    open_gripper()
    move_to(obj + (0, 0, above))
    move_to(obj + (0, 0, height))
    close_gripper()
    move_by((0, 0, lift_by))
    o = get_observation()
    return o.hand - o.object


def carry_to(target, offset=None, hop=6.0):
    """Move the held object so that the object (not the hand) ends at target.

    The hand goes to target + offset (offset = hand minus object, measured now if None) through waypoints at most
    `hop` cm apart: each short move slows down at its end, and one long fast move shook a peg out of the fingers.
    Returns the last MoveResult. About 4 simulator steps per cm.
    """
    o = get_observation()
    if offset is None:
        offset = o.hand - o.object
    start, end = o.hand, Vec3(target) + offset
    n = max(1, int(start.dist(end) / hop) + 1)
    r = None
    for i in range(1, n + 1):
        r = move_to(start + (end - start) * (i / n))
    return r


def pick_and_place(obj, target, lift_height=10.0, release=False):
    """Pick up the object at obj and put it at target (the object's position ends at target).

    Lifts to lift_height cm above the higher of obj and target, carries it over the target, lowers it onto the target,
    and opens the gripper if release. Use it for "pick X and place it at the goal", and also for "push / sweep X to the
    goal": carrying an object that can be grasped is more reliable than pushing it. For dropping into a container
    (a basket, a bin), call with release=True.
    About 250 simulator steps for 30 cm. Evidence: pick-place 35/35, push 35/35, sweep 35/35, basketball 35/35.
    """
    top = max(obj.z, target.z) + lift_height
    offset = pick_up(obj, lift_by=top - obj.z)
    carry_to(Vec3((target.x, target.y, top)), offset)
    r = carry_to(target, offset)
    if release:
        open_gripper()
    return r


def push_to(obj, target, standoff=8.0, overshoot=2.0, height=None):
    """Push a part that slides (a drawer, a sliding window, an object on the table) from obj to target.

    Moves horizontally along the obj -> target direction at the part's height (or `height`): first to `standoff` cm
    behind obj (on the side away from the target, coming down from 10 cm above), then through to `overshoot` cm past
    the target. The gripper is left as it is. Returns the MoveResult of the push.
    About 120-180 simulator steps. Evidence: drawer-close 35/35, window-open 34/35.
    """
    z = obj.z if height is None else height
    u = unit_xy(target - obj)
    start = Vec3((obj.x, obj.y, z)) - u * standoff
    move_to(start + (0, 0, 10))
    move_to(start)
    return move_to(Vec3((target.x, target.y, z)) + u * overshoot)


def press_down(obj, target_z, depth=1.0, above=8.0):
    """Press something down from above (a button's top) until the hand is depth cm below target_z.

    Closes the gripper (a compact pusher), moves `above` cm over obj, then straight down to target_z - depth. For a
    press task the goal's z is the pressed height. About 180 simulator steps. Evidence: button-press-topdown 35/35.
    """
    close_gripper()
    move_to(obj + (0, 0, above))
    return move_to(Vec3((obj.x, obj.y, target_z - depth)))


def pull_to(handle, target, approach=(0, -8, 8), regrips=10):
    """Grip a handle and pull it to target, along whatever path the mechanism allows (a door's arc, a drawer's rail).

    Moves to handle + approach (default: 8 cm in front, toward the camera, and 8 cm above), straight onto the handle,
    closes the gripper, then one long move toward the target: the controller keeps pulling while the part resists, so
    it builds up the force a door needs (short pulls stalled). Then, while time remains and the handle is more than
    1.5 cm from the target, pulls again from the handle's current position toward the target (up to `regrips` times).
    Returns the handle's final distance to the target (cm). About 230-250 simulator steps for a 55 cm door swing.
    Evidence: door-open 35/35 (short straight pulls from the hand: 23/35).
    """
    open_gripper()
    move_to(handle + approach)
    move_to(handle)
    close_gripper()
    move_to(target)
    for i in range(regrips):
        o = get_observation()
        d = target - o.object
        if d.norm() < 1.5 or o.steps_left < 8:
            break
        move_to(o.object + d * (min(10.0, d.norm() + 3) / d.norm()))
    return get_observation().object.dist(target)


def insert_held(hole, axis, offset=None, standoff=15.0, depth=3.0, rise=6.0):
    """Insert the held object (e.g. a peg, after pick_up) into a hole at `hole`, moving along a horizontal `axis`.

    axis is the unit direction from the hole toward the side the object enters from, e.g.
    unit_xy(start_position_of_object - hole) when the object starts on that side. The object is lined up `standoff` cm
    out from the hole at the hole's height (coming down from `rise` cm above), then pushed in to `depth` cm past the
    hole. offset: hand minus object while holding (from pick_up; measured now if None); the object, not the hand, is
    aligned. Returns the MoveResult of the push. About 150 simulator steps after the grasp.
    Evidence: peg-insert-side 30/35 with axis = unit_xy(peg start - hole); misses come from approaches more than ~25
    degrees off the hole's real axis, where the peg's far end catches the box.
    """
    axis = Vec3(axis)
    o = get_observation()
    if offset is None:
        offset = o.hand - o.object
    pre = Vec3((hole.x, hole.y, hole.z)) + axis * standoff
    move_to(pre + offset + (0, 0, rise))
    move_to(pre + offset)
    return move_to(Vec3((hole.x, hole.y, hole.z)) - axis * depth + offset)
