"""Steering commands (vlmrl/flexpi/command.py): parsing the VLM's forms and resolving them into hand targets."""
import numpy as np
import pytest

from vlmrl.flexpi.command import (VLM_TO_WORLD, Command, backproject, box_samples, parse, project, resolve,
                                  to_pixels)

K = np.array([[200.0, 0, 128], [0, 200.0, 128], [0, 0, 1]])


def _cam():
    """A camera 1 m above the table origin looking straight down (OpenCV axes: x right, y down, z forward)."""
    T = np.eye(4)
    T[:3, :3] = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
    T[:3, 3] = [0.0, 0.0, 1.0]
    return T


def test_parse_forms():
    c = parse({"dx": 3, "dy": -2, "dz": 40, "grip": "close"})
    assert c.kind == "delta" and np.allclose(c.values, [3, -2, 15]) and c.grip == -1.0
    c = parse({"point": [500, 250], "grip": "open", "dz": 5})
    assert c.kind == "point" and np.allclose(c.values, [500, 250]) and c.grip == 1.0 and c.dz == 5
    c = parse({"box": [100, 200, 300, 1200]})
    assert c.kind == "box" and c.values[3] == 1000 and c.grip == 0.0
    for bad in ({"point": [1]}, {"dx": 1}, [], {"box": [0, 0, 1, float("nan")]}):
        with pytest.raises(ValueError):
            parse(bad)


def test_delta_is_in_the_move_frame():
    hand = np.array([0.1, 0.2, 0.3])
    t = resolve(Command("delta", [10, 0, -5]), hand)
    assert np.allclose(t - hand, VLM_TO_WORLD @ np.array([0.10, 0.0, -0.05]))


def test_backproject_inverts_project():
    T = _cam()
    pts = np.array([[0.05, -0.02, 0.0], [-0.1, 0.08, 0.1]])
    pix = project(pts, K, T)
    depth = np.full((256, 256), np.nan)
    for (u, v), p in zip(np.round(pix).astype(int), pts):
        depth[v, u] = 1.0 - p[2]
    got = backproject(np.round(pix), depth, K, T)
    assert np.allclose(got, pts, atol=0.003)
    assert np.isnan(backproject(np.array([[0, 0]]), depth, K, T)).all()


def test_point_and_box_targets():
    T = _cam()
    depth = np.full((256, 256), 1.0)                       # the table (z = 0) everywhere
    depth[100:140, 100:140] = 0.9                          # a 10 cm high block
    look = lambda xy: backproject(to_pixels(xy, 256, 256), depth, K, T)
    hand = np.array([0.0, 0.0, 0.12])
    blk = 1000 * np.array([120, 120]) / 256
    t = resolve(Command("point", blk, dz=2.0), hand, look)
    want = backproject(np.array([[120.0, 120.0]]), depth, K, T)[0]
    assert np.isclose(t[2], 0.12) and np.allclose(t[:2], want[:2], atol=0.002)     # on top of the block, + 2 cm
    box = np.r_[1000 * np.array([96, 96]) / 256, 1000 * np.array([144, 144]) / 256]  # around the block, some table
    t = resolve(Command("box", box), hand, look)
    assert np.isclose(t[2], 0.10, atol=1e-6)               # the median of its central part: the block's top
    far = resolve(Command("point", [0, 0]), hand, look, max_delta=15.0)
    assert np.isclose(np.linalg.norm(far - hand), 0.15)
    assert box_samples([0, 0, 100, 100], k=3).min() == 25 and box_samples([0, 0, 100, 100], k=3).max() == 75
