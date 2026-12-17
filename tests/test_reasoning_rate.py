"""The reasoning-rate metric (vlmrl/trainer.py: reasoning_stats) and LIBERO's reason-then-move protocol
(vlmrl/envs/libero.py)."""
from types import SimpleNamespace

import numpy as np

from vlmrl.envs.libero import LiberoTextInterface
from vlmrl.trainer import reasoning_stats


def _traj(responses):
    return SimpleNamespace(turns=[SimpleNamespace(response=r, gen_ntok=0) for r in responses])


def test_reasoning_rate_counts_text_before_the_answer_and_thinking():
    m = reasoning_stats([_traj(['The bowl is left of the gripper, so go there first. {"dx": -5, "dy": 0, "dz": 0}',
                               '{"dx": 2, "dy": 0, "dz": 0}',
                               '<think>reach the bowl first, it is on the left</think>{"dx": 1, "dy": 0, "dz": 0}',
                               'ok {"dx": 1, "dy": 0, "dz": 0}'])], "rollout")
    assert np.isclose(m["rollout/reason_frac"], 0.5) and m["rollout/reason_chars"] > 10
    assert reasoning_stats([], "rollout") == {}


def test_reason_prompt_and_parse():
    plain, reason = LiberoTextInterface(), LiberoTextInterface(reason="always")
    st = {"instruction": "put the bowl on the plate"}
    assert "reply with only" in plain.system_prompt(st) and "first write" in reason.system_prompt(st)
    a = reason.parse_action('The bowl is left and below: move there with the gripper open. '
                            '{"dx": -5.0, "dy": 1.0, "dz": -3.0, "grip": "open"}')
    assert np.allclose(a, [-5.0, 1.0, -3.0, 1.0])
