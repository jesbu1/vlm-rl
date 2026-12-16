"""Visual domains (vlmrl/flexpi/domain.py): the rotation helpers on CPU; applying R to a small MuJoCo scene when
MuJoCo is installed (skipped otherwise)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from vlmrl.flexpi.domain import DOMAINS, _axis_quat, _quat_mul


def test_quaternion_helpers():
    q = _quat_mul(_axis_quat((0, 0, 1), 90), _axis_quat((0, 0, 1), 90))
    assert np.allclose(np.abs(q), [0, 0, 0, 1], atol=1e-9)                 # 180 degrees about z
    assert np.allclose(_quat_mul([1, 0, 0, 0], [0.5, 0.5, 0.5, 0.5]), [0.5, 0.5, 0.5, 0.5])
    r = DOMAINS["R"]
    assert DOMAINS["S"] is None and r.texrepeat == 2.0 and 0 < abs(r.cam_yaw) < 5 and np.linalg.norm(r.cam_offset) < 0.1


XML = """<mujoco><asset><texture name="t" type="2d" builtin="checker" width="8" height="8"/>
<material name="table_texture" texture="t"/><material name="plate_mat" texture="t"/></asset>
<worldbody><light name="l" pos="0 0 3" dir="0 0 -1"/><camera name="agentview" pos="1 0 1" quat="1 0 0 0"/>
<body name="table"><geom type="box" size="1 1 .1" material="table_texture"/></body>
<body name="plate_1_main"><geom type="sphere" size=".1" material="plate_mat"/></body></worldbody></mujoco>"""


def test_apply_domain_edits_the_scene_not_the_objects_and_survives_resets():
    mujoco = pytest.importorskip("mujoco")
    from vlmrl.flexpi.domain import apply_domain
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    sim = NS(model=NS(_model=model), forward=lambda: mujoco.mj_forward(model, data))
    inner = NS(sim=sim, objects_dict={"plate_1": None}, fixtures_dict={})
    env = NS(env=inner, reset=lambda: "obs")
    apply_domain(env, "R")
    r = DOMAINS["R"]
    assert np.allclose(model.cam_pos[0], np.array([1, 0, 1]) + r.cam_offset)
    assert np.allclose(model.light_diffuse[0], r.light_diffuse)
    assert np.allclose(model.mat_rgba[0, :3], [0.52, 0.80, 0.76]) and np.allclose(model.mat_rgba[1, :3], 1.0)  # table only
    cam = np.array(model.cam_pos[0])
    env.reset()                                       # the same model: nothing applied twice
    assert np.allclose(model.cam_pos[0], cam) and apply_domain(env, "R") is env
