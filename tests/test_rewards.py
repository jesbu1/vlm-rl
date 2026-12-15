import numpy as np
import pytest

from conftest import make_traj
from vlmrl.rewards import (ScoreFnPreference, bradley_terry, build_reward, combine, efficiency_bonus,
                           format_penalty, info_reward, preference_reward, return_reward, success_reward)


def test_success_and_return():
    g = [[make_traj(success=True), make_traj(success=False)]]
    assert success_reward()(g) == [[1.0, 0.0]]
    assert return_reward()(g) == [[1.0, 0.0]]


def test_info_reward_reductions():
    t = make_traj(dist=0.5, n_turns=3)  # dists: 1.5, 1.5, 0.5
    assert info_reward("dist", "last", -1.0)([[t]]) == [[-0.5]]
    assert info_reward("dist", "sum")([[t]]) == [[3.5]]
    assert info_reward("dist", "min")([[t]]) == [[0.5]]
    assert info_reward("dist")([[make_traj(n_turns=0)]]) == [[0.0]]


def test_format_and_efficiency():
    assert format_penalty(2.0)([[make_traj(n_turns=4, invalid=1)]]) == [[-0.5]]
    e = efficiency_bonus(1.0, max_turns=10)
    assert e([[make_traj(success=True, n_turns=2), make_traj(success=False, n_turns=2)]]) == [[0.8, 0.0]]


def test_combine_weights():
    g = [[make_traj(success=True, n_turns=2, invalid=1)]]
    assert np.allclose(combine((success_reward(), 2.0), (format_penalty(1.0), 0.5))(g), [[2.0 - 0.25]])


def test_build_reward_specs():
    g = [[make_traj(dist=1.0, success=True), make_traj(dist=2.0)]]
    assert build_reward("success")(g) == [[1.0, 0.0]]
    assert np.allclose(build_reward("success+0.5*neg_dist")(g), [[0.5, -1.0]])
    assert np.allclose(build_reward("2*success+format")(g), [[2.0, 0.0]])
    s = build_reward("pref_oracle_dist")(g)[0]
    assert s[0] > s[1]
    with pytest.raises(KeyError):
        build_reward("nonexistent")


def test_build_reward_from_module_path():
    s = build_reward("examples.toy_wam:make_reward")([[make_traj(dist=0.1), make_traj(dist=3.0)]])[0]
    assert s[0] > s[1]


DIST_PREF = ScoreFnPreference(lambda t: -t.turns[-1].result.info["dist"], tau=0.3)


@pytest.mark.parametrize("mode", ["winrate", "bt"])
def test_preference_ranks(mode):
    g = [make_traj(dist=d) for d in (3.0, 0.5, 2.0, 1.0)]
    s = preference_reward(DIST_PREF, mode)([g])[0]
    assert list(np.argsort(s)) == [0, 2, 3, 1]


def test_winrate_range_and_multiple_groups():
    groups = [[make_traj(dist=d) for d in (1, 2, 3)], [make_traj(dist=d) for d in (5, 4)]]
    s = preference_reward(DIST_PREF)(groups)
    assert len(s) == 2 and len(s[0]) == 3 and len(s[1]) == 2
    assert all(0 <= v <= 1 for row in s for v in row)
    assert s[1][1] > s[1][0]
    assert np.isclose(np.mean(s[0]), 0.5)  # winrates in a group always average to 1/2


class PositionBiased:
    """Always prefers whichever trajectory is shown first."""
    def compare(self, pairs):
        return np.ones(len(pairs))


def test_both_orders_cancel_position_bias():
    s = preference_reward(PositionBiased())([[make_traj(), make_traj(), make_traj()]])[0]
    assert np.allclose(s, 0.5)


def test_max_pairs_subsamples():
    calls = []

    class Counting:
        def compare(self, pairs):
            calls.append(len(pairs))
            return np.full(len(pairs), 0.5)
    preference_reward(Counting(), max_pairs=5)([[make_traj() for _ in range(8)]])
    assert calls == [5, 5]  # 28 pairs -> 5, queried in both orders


def test_bradley_terry_recovers_order():
    s = bradley_terry(3, [(0, 1), (1, 2), (0, 2)], np.array([0.9, 0.9, 0.9]))
    assert s[0] > s[1] > s[2]
    assert np.isclose(np.mean(s), 0, atol=1e-6)


def test_score_fn_preference_is_logistic():
    pm = ScoreFnPreference(lambda t: t.turns[-1].result.info["dist"], tau=1.0)
    p = pm.compare([(make_traj(dist=1), make_traj(dist=1)), (make_traj(dist=2), make_traj(dist=1))])
    assert np.isclose(p[0], 0.5) and np.isclose(p[1], 1 / (1 + np.exp(-1)))


def _mw(progress, success=False):
    t = make_traj(success=success)
    t.turns[-1].result.obs.extras = {"mw_progress": progress}
    return t


def test_pref_mw_ranks_by_success_then_final_metaworld_reward():
    g = [_mw(1.0), _mw(9.5, success=True), _mw(4.0), _mw(0.2)]
    s = build_reward("pref_mw")([g])[0]
    assert list(np.argsort(s)) == [3, 0, 2, 1]
    assert np.allclose(build_reward("mw_progress")([g])[0], [1.0, 9.5, 4.0, 0.2])


def test_pref_mw_ties_have_no_spread():
    """Practically equal outcomes (within 2%) are ties: the group has no signal and DAPO drops it."""
    s = build_reward("pref_mw")([[_mw(0.053), _mw(0.0531), _mw(0.0535)]])[0]
    assert np.std(s) == 0


def test_pref_mw_orders_small_rewards_far_from_the_object():
    """Push far from the puck: 0.026 (26 cm), 0.033 (24 cm), 0.072 (13 cm) must still be ranked, not tied."""
    s = build_reward("pref_mw")([[_mw(0.033), _mw(0.072), _mw(0.026)]])[0]
    assert list(np.argsort(s)) == [2, 0, 1] and np.std(s) > 0.1


def test_pref_mw_ranks_invalid_endings_last():
    """Stopping early on an invalid reply must not beat moving: early on, moving usually lowers the reward."""
    stopped = _mw(0.05)
    stopped.end_reason = "invalid"
    moved_away = _mw(0.026)
    moved_away.end_reason = "max_turns"
    s = build_reward("pref_mw")([[stopped, moved_away, _mw(0.07)]])[0]
    assert s[0] < s[1] < s[2]


def _mwo(progress, obj_cm, success=False, end="max_turns"):
    t = _mw(progress, success)
    t.turns[-1].result.obs.extras["mw_obj_dist"] = obj_cm / 100.0
    t.end_reason = end
    return t


def test_pref_mw_obj_ranks_object_progress_above_the_dense_reward():
    """Push: holding the puck where it is (dense 5.5, puck 15 cm from the goal) must lose to pushing it 4 cm closer
    and letting go (dense 0.8); pref_mw ranks them the other way."""
    hold, pushed = _mwo(5.5, 15.0), _mwo(0.8, 11.0)
    far = _mwo(0.03, 15.2)                            # hand away, puck untouched (within 1 cm of hold: dense decides)
    win, bad = _mwo(10.0, 4.0, success=True), _mwo(9.0, 1.0, end="invalid")
    s = build_reward("pref_mw_obj")([[hold, pushed, far, win, bad]])[0]
    assert list(np.argsort(s)) == [4, 2, 0, 1, 3]
    old = build_reward("pref_mw")([[hold, pushed]])[0]
    assert old[0] > old[1]


def test_pref_mw_obj_ties_have_no_spread():
    s = build_reward("pref_mw_obj")([[_mwo(0.053, 15.0), _mwo(0.0531, 15.4), _mwo(0.0535, 14.6)]])[0]
    assert np.std(s) == 0


def test_lex_preference_first_differing_key_decides():
    from vlmrl.rewards import LexPreference
    a, b = make_traj(dist=1), make_traj(dist=3)
    pm = LexPreference([(lambda t: 0.0, 0.5), (lambda t: -t.turns[-1].result.info["dist"], 1.0)])
    assert list(pm.compare([(a, b), (b, a), (a, a)])) == [1.0, 0.0, 0.5]


def _traj_with(actions, refs, start=None, final_image=None):
    from vlmrl.types import Obs, StepResult, Trajectory, Turn
    t = Trajectory(group_id=0, start_state=start or {})
    for a, r in zip(actions, refs):
        res_obs = Obs(image=final_image)
        t.turns.append(Turn(Obs(extras={} if r is None else {"ref_action": r}), "reply",
                            None if a is None else np.asarray(a, float), StepResult(res_obs, 0.0, False, info={})))
    return t


def test_action_alignment_scores_moves_against_the_reference():
    from vlmrl.rewards import action_alignment
    fn = action_alignment(sigma_cm=2.0, grip_weight=0.25)
    same = _traj_with([[3, 0, 0, 1]], [[3, 0, 0, 1]])
    off = _traj_with([[3, 2, 0, -1]], [[3, 0, 0, 1]])            # 2 cm off and the wrong grip
    invalid = _traj_with([None], [[3, 0, 0, 1]])
    long_same = _traj_with([[40, 0, 0, 1]], [[10, 0, 0, 1]])     # both shortened to the 10 cm the controller executes
    unref = _traj_with([[1, 1, 1, 1]], [None])                   # no reference: nothing to score
    (s,) = fn([[same, off, invalid, long_same, unref]])
    assert s[0] == pytest.approx(1.0) and s[3] == pytest.approx(1.0)
    assert s[1] == pytest.approx(0.75 * np.exp(-0.5)) and s[2] == 0.0 and s[4] == 0.0


def test_vlm_judge_preference_parses_answers_and_binds_through_combine():
    from vlmrl.rewards import VLMJudgePreference, bind_reward, combine, preference_reward
    bright, dark = np.full((8, 8, 3), 200, np.uint8), np.zeros((8, 8, 3), np.uint8)
    a = _traj_with([[1, 0, 0, 1]], [None], {"env_name": "push-v3"}, bright)
    b = _traj_with([[1, 0, 0, 1]], [None], {"env_name": "push-v3"}, dark)
    seen = []

    class Gen:                                                   # judges by brightness: the brighter frame "won"
        base_model, current = "base", "lora-7"

        def generate(self, convs, max_new_tokens, temperature):
            seen.append((self.current, temperature))
            out = []
            for c in convs:
                imgs = [x["image"] for x in c[0]["content"] if x["type"] == "image"]
                out.append("<think>hm</think> A" if np.asarray(imgs[0]).mean() > np.asarray(imgs[1]).mean() else "B.")
            return out
    judge = VLMJudgePreference(use="base")
    rf = combine((preference_reward(judge), 1.0), (lambda groups: [[0.0] * len(g) for g in groups], 1.0))
    with pytest.raises(RuntimeError):
        rf([[a, b]])
    bind_reward(rf, generator=Gen())
    (s,) = rf([[a, b]])
    assert s == [1.0, 0.0]                                       # both orders asked, position bias cancels
    assert seen and all(m == "base" and t == 0.0 for m, t in seen)
    assert "Push the puck" in VLMJudgePreference._task(a)


def test_wam_object_first_ranks_success_then_object_to_goal():
    from types import SimpleNamespace as NS

    import numpy as np

    from vlmrl.rewards import wam_object_first

    def t(success, obj, goal, p=0.0, end="max_turns"):
        res = NS(obs=NS(extras={"object_offset": obj, "goal_offset": goal}), info={"success_prob": p})
        return NS(turns=[NS(result=res)], success=success, end_reason=end)
    pref = wam_object_first()
    near, far = t(False, [0, 0, 0], [1, 0, 0]), t(False, [0, 0, 0], [5, 0, 0])
    assert pref.compare([(t(True, [0, 0, 0], [9, 0, 0]), near)])[0] == 1.0          # success first
    assert pref.compare([(near, far), (far, near)]).tolist() == [1.0, 0.0]          # then the object nearer the goal
    unknown = t(False, [0, 0, 0], None, p=0.3)
    assert pref.compare([(near, unknown)])[0] == 0.0                                # no goal: tie, then success prob
    assert pref.compare([(t(False, [0, 0, 0], [1.5, 0, 0]), near)])[0] == 0.5       # within 1 cm: tie
    assert pref.compare([(near, t(True, [0, 0, 0], [0, 0, 0], end="invalid"))])[0] == 1.0
    assert np.isfinite(pref.compare([(unknown, unknown)])).all()
    reach = wam_object_first(reach=True)                       # the object as far from its goal: the hand nearer it
    hand_near, hand_far = t(False, [1, 0, 0], [6, 0, 0]), t(False, [4, 0, 0], [9, 0, 0])
    assert pref.compare([(hand_near, hand_far)])[0] == 0.5 and reach.compare([(hand_near, hand_far)])[0] == 1.0


def test_wam_value_first_ranks_success_then_value():
    from types import SimpleNamespace as NS

    from vlmrl.rewards import build_reward, wam_value_first

    def t(success, value=None, end="max_turns"):
        info = {} if value is None else {"value": value}
        return NS(turns=[NS(result=NS(info=info))], success=success, end_reason=end)
    pref = wam_value_first(margin=0.02, object_tiebreak=False)
    assert pref.compare([(t(True, 0.1), t(False, 0.9))])[0] == 1.0          # success first
    assert pref.compare([(t(False, 0.6), t(False, 0.3))])[0] == 1.0          # then the higher value
    assert pref.compare([(t(False, 0.30), t(False, 0.31))])[0] == 0.5        # within the margin: a tie
    assert wam_value_first().compare([(t(False, 0.300), t(False, 0.310))])[0] == 0.0   # default margin 0.005
    assert pref.compare([(t(False, 0.5), t(False))])[0] == 0.5               # no value: a tie
    assert callable(build_reward("pref_wam_value"))

    def u(value, obj, goal):
        res = NS(info={"value": value}, obs=NS(extras={"object_offset": obj, "goal_offset": goal}))
        return NS(turns=[NS(result=res)], success=False, end_reason="max_turns")
    near, far = u(0.5, [1, 0, 0], [6, 0, 0]), u(0.502, [4, 0, 0], [9, 0, 0])   # value and object tie; the hand nearer
    assert wam_value_first().compare([(near, far)])[0] == 0.5
    assert wam_value_first(reach=True).compare([(near, far), (far, near)]).tolist() == [1.0, 0.0]
    assert callable(build_reward("pref_wam_value_reach"))
