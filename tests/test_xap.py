"""X-as-Policies on Metaworld (vlmrl/harness, vlmrl/envs/xap.py) on CPU with stand-ins: the facts and prompt, the
program audit, episodes run through x_harness's runner, the split rules, the worker pool's failure handling, the
one-turn env with the existing rewards, and a trainer step. Needs the `xap` extra (x_harness: numpy only)."""
import numpy as np
import pytest

xh = pytest.importorskip("x_harness")

import xap_fakes as F  # noqa: E402
from conftest import FakePolicy  # noqa: E402
from vlmrl.harness import runner as R  # noqa: E402
from vlmrl.harness import xap_metaworld as X  # noqa: E402


def _bench(**kw):
    return X.MetaWorldBenchmark("FAKE", sim=F.PointWorld(), sampler=F.FakeSampler, **kw)


def _start(task="reach-v3", variation=3, split="train"):
    return {"benchmark": "FAKE", "split": split, "env_name": task, "task": variation, "seed": 1}


def _job(source, task="reach-v3", **kw):
    return {"start_state": _start(task), "source": source, "sim": F.FAKE_SIM, **kw}


# ----------------------------------------------------------------------------- what the code writer reads

def test_facts_and_prompt_follow_the_harness_and_the_binding():
    b = _bench()
    p = X.write_prompt(b, "reach-v3")
    for part in ("class Program", "== THE ROBOT AND ITS ACTIONS ==", "centimetres", 'obs["goal"]', '"control": "move"',
                 "Task: reach-v3. Instruction: Move the hand to the goal position.", "== YOUR TASK NOW =="):
        assert part in p, part
    assert '"control": "policy"' not in p and X.VISION_TEXT in p
    pb = X.write_prompt(_bench(policy=F.ScriptedPolicy()), "reach-v3")
    assert '"control": "policy"' in pb and F.ScriptedPolicy.about in pb
    assert b.tasks() == ["pick-place-v3", "reach-v3", "push-v3"] and b.test_tasks() == ["push-v3"]


def test_check_program_takes_the_last_block_and_applies_the_audit():
    assert X.check_program(F.reply(F.REACH)) == F.REACH.strip("\n") + "\n"
    assert X.check_program("no code here") is None
    assert X.check_program(F.reply(F.IMPORTS_OS)) is None                      # import outside the allowlist
    assert X.check_program(F.reply("class Program:\n    def get_action(self):\n        return {}\n")) is None
    two = F.reply("x = 1") + F.reply(F.REACH)
    assert X.check_program(two) == F.REACH.strip("\n") + "\n"


# ----------------------------------------------------------------------------- episodes through x_harness

def test_episode_observation_controls_and_goal_once():
    ep = _bench().episode_from_start(_start())
    o = ep.observe()
    assert set(o) == {"tcp", "scene_graph", "controls", "remaining_steps", "env_step", "goal"}
    assert o["controls"] == ["move", "gripper", "done"] and o["remaining_steps"] == 100
    out = ep.execute({"control": "move", "xyz": [0.0, 0.0, 15.0]})
    assert out["status"] == "reached" and out["steps"] == 5 and "goal" not in ep.observe()
    with pytest.raises(xh.ProgramError):
        ep.execute({"control": "policy", "instruction": None, "steps": 2})     # no base policy bound
    with pytest.raises(xh.ProgramError):
        ep.execute({"control": "move", "xyz": [0, 0, 999]})                    # outside the contract's bounds


def test_programs_solve_the_point_world_through_evaluate():
    b = _bench()
    reach = xh.evaluate(b, F.REACH, "reach-v3", X.TRAIN_SEEDS[:3])
    assert reach["successes"] == 3 and all(r["status"] == "success" for r in reach["episodes"])
    pick = xh.evaluate(b, F.PICK_PLACE, "pick-place-v3", X.TRAIN_SEEDS[:3])
    assert pick["successes"] == 3 and pick["episodes"][0]["diagnostics"]["progress"] == 1.0
    fail = xh.evaluate(b, F.REACH, "pick-place-v3", X.TRAIN_SEEDS[:2])        # the hand, not the object, at the goal
    assert fail["successes"] == 0 and fail["episodes"][0]["status"] == "step_limit"


def test_split_rules_heldout_tasks_have_no_training_episodes():
    b = _bench()
    with pytest.raises(xh.SplitViolation):
        b.make_episode("push-v3", X.TRAIN_SEEDS[0], split="train")
    with pytest.raises(xh.SplitViolation):
        b.make_episode("reach-v3", 0, split="test")                            # test seeds need allow_test
    ep = _bench(allow_test=True).make_episode("push-v3", 0, split="test")
    assert ep.start["split"] == "test"
    with pytest.raises(xh.SplitViolation):
        ep.diagnostics()


def test_base_policy_control_runs_moves():
    pol = F.ScriptedPolicy()
    b = _bench(policy=pol)
    res = xh.evaluate(b, F.POLICY, "reach-v3", X.TRAIN_SEEDS[:2])
    assert res["successes"] == 2 and pol.calls >= 2


def test_run_program_statuses_and_validity():
    ok = X.run_program(_job(F.REACH))
    assert ok["success"] and not ok["invalid"] and ok["status"] == "success" and ok["mw_obj_dist"] < 0.015
    for src, status in ((F.RAISES, "program_error"), (F.BAD_ACTION, "program_error"), (F.IMPORTS_OS, "refused")):
        r = X.run_program(_job(src))
        assert r["status"] == status and r["invalid"] and not r["success"] and r["program_error"], src
    slow = X.run_program(_job(F.LOOPS, deadlines={"get_action": 0.2}))
    assert slow["status"] == "program_error" and "no return within" in slow["program_error"]
    plain_fail = X.run_program(_job(F.REACH, task="pick-place-v3"))
    assert plain_fail["status"] == "step_limit" and not plain_fail["invalid"]
    assert "[episode] step_limit" in X.report(plain_fail)


def test_evolution_loop_evolves_on_training_seeds_only_and_freezes(tmp_path):
    from x_harness.harness.evolution import EvolutionLoop
    b = _bench()
    vlm = xh.ScriptedVLM([F.reply(F.REACH), "NOTES:\ngrasp first\n" + F.reply(F.PICK_PLACE)])
    out = str(tmp_path / "pick-place-v3.py")
    res = EvolutionLoop(b, "pick-place-v3", vlm, rounds=4, out=out).run()
    assert [h["verdict"] for h in res["history"]] == ["start:draft", "promoted"]
    assert res["evaluation"]["successes"] == res["evaluation"]["n"] == len(X.TRAIN_SEEDS)
    assert xh.load_frozen(out)[0] == res["source"] and vlm.calls == 2
    assert "Task: pick-place-v3" in xh.harness.vlm.request_text(vlm.requests[1]["contents"])
    with pytest.raises(xh.SplitViolation):                                  # a held-out task cannot be evolved
        EvolutionLoop(b, "push-v3", xh.ScriptedVLM([F.reply(F.REACH)]), rounds=1).run()


def test_local_vlm_sends_one_text_with_template_kwargs_and_sampling():
    import json
    seen = {}

    def post(url, headers, body, timeout):
        seen.update(url=url, body=body)
        return 200, json.dumps({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                                "usage": {"prompt_tokens": 3, "completion_tokens": 1}})
    vlm = X.local_vlm("Qwen/Qwen3.5-9B", "http://h:1/v1", chat_template_kwargs={"enable_thinking": False},
                      temperature=0.0, post=post)
    assert vlm.generate(["context", "request"], system=X.SYSTEM).text == "ok"
    body = seen["body"]
    assert seen["url"] == "http://h:1/v1/chat/completions" and body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["messages"] == [{"role": "system", "content": X.SYSTEM}, {"role": "user", "content": "context\n\nrequest"}]
    assert body["temperature"] == 0.0


# ----------------------------------------------------------------------------- the worker pool

def test_worker_pool_survives_exceptions_timeouts_crashes_and_stdout():
    pool = R.WorkerPool("xap_fakes:job_fn", workers=2, timeout_s=3.0)
    try:
        jobs = [{"kind": "ok", "x": 1}, {"kind": "raise"}, {"kind": "sleep", "s": 30}, {"kind": "exit"},
                {"kind": "print"}, {"kind": "ok", "x": 5}]
        out = pool.map(jobs)
        assert out[0] == {"ok": 2} and out[5] == {"ok": 10} and out[4] == {"ok": "printed"}
        assert out[1]["error"] == "exception" and "bad job" in out[1]["message"]
        assert out[2]["error"] == "timeout" and out[3]["error"] == "crash"
        assert pool.map([{"kind": "ok", "x": 3}] * 3) == [{"ok": 6}] * 3        # replaced workers serve on
    finally:
        pool.close()


def test_worker_that_cannot_start_raises_instead_of_failing_jobs():
    pool = R.WorkerPool("no_such_module_xap:fn", workers=1, timeout_s=5.0)
    try:
        with pytest.raises(R.WorkerStartError):
            pool.map([{"kind": "ok", "x": 1}])
    finally:
        pool.close()


def test_worker_memory_cap_turns_runaway_allocation_into_an_error():
    import sys
    if not sys.platform.startswith("linux"):
        pytest.skip("RLIMIT_AS is not enforced on macOS")
    pool = R.WorkerPool("xap_fakes:job_fn", workers=1, timeout_s=30.0, mem_gb=2.0)
    try:
        out = pool.map([{"kind": "alloc", "bytes": 4 * 2**30}, {"kind": "alloc", "bytes": 1000}])
        assert out[0]["error"] == "exception" and "MemoryError" in out[0]["type"] and out[1] == {"ok": 1000}
    finally:
        pool.close()


# ----------------------------------------------------------------------------- the one-turn env and the rewards

def _bundle(**kw):
    from vlmrl.envs.xap import make_xap_metaworld
    return make_xap_metaworld(benchmark="FAKE", sampler=F.SAMPLER, sim=F.FAKE_SIM, workers=2, timeout_s=20.0, **kw)


def test_one_turn_env_runs_programs_in_workers_and_feeds_the_rewards():
    from vlmrl.rewards import build_reward
    from vlmrl.rollout import rollout
    b = _bundle()
    env = b.make_vec_env()
    try:
        replies = [F.reply(F.REACH), F.reply(F.RAISES), "I would move the arm.", F.reply(F.LOOPS),
                   F.reply(F.PICK_PLACE), F.reply(F.REACH)]
        starts = [_start("reach-v3")] * 3 + [_start("pick-place-v3")] * 3
        env.cfg.deadlines = {"get_action": 0.2}
        trajs = rollout(lambda convs: replies[:len(convs)], env, b.interface, starts, [0, 0, 0, 1, 1, 1], b.max_turns,
                        max_frames=1)
        ends = [t.end_reason for t in trajs]
        assert ends == ["success", "invalid", "invalid", "invalid", "success", "terminated"], ends
        assert [t.num_invalid for t in trajs] == [0, 1, 1, 1, 0, 0]
        assert "Task: reach-v3" in trajs[0].messages[1]["content"][0]["text"]
        assert trajs[1].turns[0].result.info["status"] == "program_error"
        assert trajs[5].turns[0].result.obs.extras["mw_obj_dist"] > 0.0
        groups = [trajs[:3], trajs[3:]]
        assert build_reward("success")(groups) == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        pref = build_reward("pref_mw_obj")(groups)
        assert pref[0][0] > pref[0][1] == pref[0][2] and pref[1][1] > pref[1][2] > pref[1][0]
    finally:
        env.close()


def test_trainer_step_and_eval_on_the_one_turn_env(tmp_path):
    import json
    from vlmrl.trainer import Trainer, TrainConfig
    b = _bundle()
    cfg = TrainConfig(out_dir=str(tmp_path), steps=1, groups_per_step=2, group_size=2, eval_every=1, eval_episodes=4,
                      max_frames=1, reward="pref_mw_obj", filter_groups=False, log_samples_every=1)
    good = F.reply(F.REACH)
    pick = lambda c: "pick-place" in c[1]["content"][0]["text"].split("Task:")[-1]
    tr = Trainer(cfg, policy=FakePolicy(lambda convs: ["no program" if pick(c) else good for c in convs]), bundle=b)
    tr.train()
    rows = [json.loads(line) for line in open(tmp_path / "metrics.jsonl")]
    assert [r["step"] for r in rows] == [0, 1] and "rollout/invalid_frac" in rows[1]
    assert rows[1]["eval/success"] == 0.0 and rows[1]["eval/invalid_frac"] == 0.0     # push: the hand is not the puck
    text = open(tmp_path / "episodes" / "eval_step1.txt").read()
    assert "--- env" in text and "[episode] step_limit" in text


# ----------------------------------------------------------------------------- real Metaworld (skipped without it)

def test_real_metaworld_primitives_and_facts():
    """Hand-written generic programs solve reach and pick-place through the primitives, and every ML10 task's object
    and goal lie where the facts text says (the frame is the corner camera's, the same for all tasks)."""
    pytest.importorskip("metaworld")
    from vlmrl.envs.metaworld import MetaWorldVecEnv, TaskSampler
    sim = X.default_sim("ML10")
    for task, src in (("reach-v3", F.REACH), ("pick-place-v3", F.PICK_PLACE_MW)):
        s = TaskSampler("ML10", "train").sample(1, np.random.default_rng(0), task=task)[0]
        r = X.run_program({"start_state": s, "source": src, "sim": sim})
        assert r["success"] and not r["invalid"], (task, X.report(r))
    vec = MetaWorldVecEnv("ML10", action_frame="camera", render=False)
    for split in ("train", "test"):
        ts = TaskSampler("ML10", split)
        for task in ts.env_names:
            obs = vec.reset(ts.sample(2, np.random.default_rng(1), task=task))
            assert obs[0].image is None
            assert np.allclose(vec.frame(0), [[0.7071, 0.7071, 0], [-0.7071, 0.7071, 0], [0, 0, 1]], atol=1e-3)
            for k in range(2):
                p = vec.positions(k)
                for key in ("object", "goal"):
                    x, y, z = p[key]
                    assert -80 <= x <= 0 and 5 <= y <= 90 and -2.5 <= z <= 45, (task, key, p[key])
                assert vec.max_path(k) == 500 and vec.path_length(k) == 0
    vec.close()
