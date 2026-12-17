"""Dead-reckoned goal objects of imagined multi-move episodes (vlmrl/flexpi/wam.py: Entities)."""
import numpy as np

from vlmrl.flexpi.server import VLM_TO_WORLD
from vlmrl.flexpi.wam import Entities


def _ents():
    hand = np.array([0.0, 0.0, 0.2])
    obj, tgt = np.array([0.1, 0.0, 0.0]), np.array([0.0, 0.2, 0.0])
    lines = [{"name": "bowl", "offset": VLM_TO_WORLD.T @ (obj - hand) * 100}, {"name": "plate",
                                                                               "offset": VLM_TO_WORLD.T @ (tgt - hand) * 100}]
    return hand, obj, tgt, Entities.from_start(lines, hand, goal_pos=np.r_[obj, tgt])


def test_from_start_and_lines():
    hand, obj, tgt, e = _ents()
    assert np.allclose(e.pos, [obj, tgt]) and e.goals == [(0, 1)]
    assert np.allclose(e.lines(hand)[0]["offset"], VLM_TO_WORLD.T @ (obj - hand) * 100, atol=1e-4)
    assert e.progress() == 0.0


def test_grasp_carry_release():
    hand, obj, tgt, e = _ents()
    at_obj = obj + np.array([0, 0, 0.01])
    e.update(hand, at_obj, False, False)                   # reach, open: nothing held
    assert e.held is None
    e.update(at_obj, at_obj, False, True)                  # close on it
    assert e.held == 0
    above_tgt = tgt + np.array([0, 0, 0.08])
    e.update(at_obj, above_tgt, True, True)                # carry it above the target
    assert np.allclose(e.pos[0], obj + (above_tgt - at_obj)) and e.progress() < 1.0
    e.update(above_tgt, above_tgt, True, False)            # open: it comes to rest on the target
    assert e.held is None and np.allclose(e.pos[0], tgt) and np.isclose(e.progress(), 1.0)
    e.update(above_tgt, at_obj, False, True)               # close again where it is not: nothing held
    e.update(at_obj, above_tgt, True, False)               # a carried move that drops nothing changes nothing
    assert np.allclose(e.pos[0], tgt)


def test_closing_far_from_objects_grasps_nothing():
    hand, obj, tgt, e = _ents()
    e.update(hand, hand, False, True)
    assert e.held is None
    e.update(hand, obj, True, True)                        # closed already: no grasp on arrival
    assert e.held is None and np.allclose(e.pos[0], obj)


def test_cond_experiment_composes():
    from vlmrl.config import compose
    from vlmrl.rewards import build_reward
    c = compose(["experiment=libero_flexpi_cond", "env_kwargs.starts_dir=/tmp/x"])
    assert c.env == "libero_flexpi_wam" and c.env_kwargs["wam_max_turns"] == 4 and c.env_kwargs["reason"] == "always"
    assert c.max_new_tokens == 256 and c.bc_steps == 0
    build_reward(c.reward)
