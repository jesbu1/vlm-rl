"""The ASPIRE-style code-as-policy harness (vlmrl/harness/aspire_metaworld.py) and its one-turn env
(vlmrl/envs/metaworld_code.py), on the CPU point-mass stand-in for Metaworld (vlmrl/harness/fakes.py)."""
import json
import os

import numpy as np
import pytest

from vlmrl.harness import aspire_metaworld as H
from vlmrl.harness.fakes import FakeSampler, PointMassVecEnv

FAKE = "vlmrl.harness.fakes:PointMassVecEnv"

PICK = """
obs = get_observation()
open_gripper()
move_to(obs.object + (0, 0, 8))
move_to(obs.object)
close_gripper()
move_by((0, 0, 10))
move_to(obs.goal + (0, 0, 5))
move_to(obs.goal)
result = {"done": True}
"""


def _state(name="pick-fake", task=3):
    return {"benchmark": "FAKE", "split": "train", "env_name": name, "task": task, "seed": 0,
            "instruction": "Pick up the puck and place it at the goal."}


@pytest.mark.parametrize("code,msg", [
    ("import os", "import"),
    ("from math import sqrt", "ImportFrom"),
    ("x = (1).__class__", "attribute"),
    ("x = __import__('os')", "name"),
    ("s = '{0.__class__}'.format(1)", "format"),
    ("try:\n    pass\nexcept:\n    pass", "bare"),
    ("class A:\n    pass", "ClassDef"),
    ("x = getattr(move_to, 'y')", "getattr"),
    ("def _f():\n    pass", "start with"),
    ("x = (", "syntax"),
    ("move_by((0, 0, 1))\nreturn", "syntax"),       # a compile-time error (Qwen3.5-9B wrote top-level return)
])
def test_validator_rejects_escape_hatches(code, msg):
    with pytest.raises(ValueError, match=msg):
        H.validate(code)


def test_validator_accepts_ordinary_programs():
    H.validate("import math\nfrom_list = sorted([3, 1], key=lambda v: -v)\nresult = math.sqrt(4)\n"
               "try:\n    move_to((0, 0, 1))\nexcept Exception as e:\n    print(f'failed {e}')\n")
    H.validate(H.load_library("metaworld"), "<library>")          # the skill library follows the same rules


MAIN_IDIOM = """
def main():
    obs = get_observation()
    open_gripper()
    move_to(obs.object + (0, 0, 8))
    move_to(obs.object)
    close_gripper()
    move_by((0, 0, 10))
    move_to(obs.goal + (0, 0, 5))
    move_to(obs.goal)

if __name__ == "__main__":
    main()
"""


def test_main_idiom_runs_but_other_dunders_stay_forbidden():
    """`if __name__ == "__main__": main()` (what Qwen3.5-9B writes) is a valid program that runs main(); reading
    `__name__` is the only underscore name allowed."""
    out = H.run_program(MAIN_IDIOM, PointMassVecEnv(), _state())
    assert out["program_ok"] and out["task_success"], out
    for bad in ("__name__ = 'x'", "x = __builtins__", "x = __file__", "x = move_to.__name__", "x = __import__"):
        with pytest.raises(ValueError):
            H.validate(bad)


def test_vec3_arithmetic():
    v = H.Vec3((1, 2, 3))
    assert v + (1, 1, 1) == (2, 3, 4) and (1, 1, 1) + v == (2, 3, 4) and v - (1, 2, 3) == (0, 0, 0)
    assert (2 * v).z == 6 and (v / 2).x == 0.5 and (-v).y == -2 and H.Vec3((3, 4, 0)).norm() == 5.0
    assert v.dist((1, 2, 0)) == 3.0
    with pytest.raises(ValueError):
        H.Vec3((1, 2))


def test_pick_program_succeeds_and_records_a_trace(tmp_path):
    rec = H.TraceRecorder(str(tmp_path / "ep"), frames=True)
    out = H.run_program(PICK, PointMassVecEnv(render=True), _state(), recorder=rec)
    assert out["task_success"] and out["program_ok"] and not out["invalid"]
    assert out["termination_reason"] == "task_succeeded"       # success ends the program at once
    assert out["mw_obj_dist"] < 0.02 < out["obj_dist_start"]
    ep = tmp_path / "ep"
    outcome = json.loads((ep / "outcome.json").read_text())
    events = [json.loads(line) for line in (ep / "events.jsonl").read_text().splitlines()]
    assert outcome["task_success"] and events[0]["tool"] == "get_observation"
    moves = [e for e in events if e["tool"] in ("move_to", "move_by")]
    assert moves and all(len(e["hand"]) == 2 and len(e["object"]) == 2 for e in moves)
    assert (ep / "program.py").read_text() == PICK and (ep / "sheet.png").exists()
    assert len(os.listdir(ep / "keyframes")) >= len(moves)


def test_unfinished_program_is_valid_but_fails():
    out = H.run_program("obs = get_observation()\nmove_by((0, 0, 5))\nresult = obs.hand.z", PointMassVecEnv(),
                        _state())
    assert out["program_ok"] and not out["task_success"] and not out["invalid"]
    assert out["termination_reason"] == "program_completed" and out["result"] == 20.0


@pytest.mark.parametrize("code,reason", [
    ("move_to((0, 0, 1))\nx = 1 / 0", "program_error"),
    ("import numpy", "program_rejected"),
    ("move_to((0, 0, 'a'))", "program_error"),
    ("while True:\n    pass", "timeout"),
])
def test_bad_programs_are_invalid(code, reason):
    out = H.run_program(code, PointMassVecEnv(), _state(), timeout_s=1.0)
    assert out["invalid"] and not out["task_success"] and out["termination_reason"] == reason
    if reason == "program_error":
        assert "<program> line" in out["error"]


def test_programs_cannot_move_after_the_episode_ends():
    code = PICK + "\nresult = 'unreachable'"
    out = H.run_program("try:\n" + "\n".join("    " + ln for ln in PICK.strip().splitlines())
                        + "\nfinally:\n    move_by((0, 0, 30))\n", PointMassVecEnv(), _state())
    assert out["task_success"] and code


def test_path_limit_ends_the_episode():
    out = H.run_program("for i in range(1000):\n    move_by((0, 0, 1 if i % 2 else -1))\n", PointMassVecEnv(), _state())
    assert out["termination_reason"] == "environment_truncated" and out["sim_steps"] == 500 and not out["invalid"]


def test_library_functions_are_callable_from_programs():
    lib = "def lift(cm=10.0):\n    \"\"\"Raise the hand.\"\"\"\n    return move_by((0, 0, cm))\n"
    out = H.run_program("r = lift(5)\nresult = r.hand.z", PointMassVecEnv(), _state(), library=lib)
    assert out["program_ok"] and out["result"] == 25.0
    doc = H.library_doc(lib)
    assert "lift(cm=10.0)" in doc and "Raise the hand." in doc


def test_pool_runs_programs_in_subprocesses_with_timeouts(tmp_path):
    pool = H.ProgramPool(2, timeout_s=2.0, grace_s=5.0, vec_factory=FAKE, log_dir=str(tmp_path / "logs"))
    try:
        jobs = [{"id": i, "code": c, "start_state": _state(task=i)} for i, c in enumerate(
            [PICK, "while True:\n    pass", "x = 1 / 0", PICK])]
        outs = pool.run(jobs)
        assert [o["id"] for o in outs] == [0, 1, 2, 3]
        assert outs[0]["task_success"] and outs[3]["task_success"]
        assert outs[1]["termination_reason"] == "timeout" and outs[1]["invalid"]
        assert outs[2]["termination_reason"] == "program_error"
        # a program that defeats its alarm (an exception-swallowing finally) is killed with its worker
        swallow = "def f():\n    try:\n        while True:\n            pass\n    finally:\n        return 1\nwhile True:\n    f()\n"
        o = pool.run([{"id": 9, "code": swallow, "start_state": _state(), "timeout_s": 0.5}])[0]
        assert o["termination_reason"] == "timeout" and o["invalid"]
        assert pool.run([{"id": 10, "code": PICK, "start_state": _state()}])[0]["task_success"]   # restarted
    finally:
        pool.close()


def test_batch_spec_runs_variations_and_summarizes(tmp_path):
    bdir = tmp_path / "batch"
    bdir.mkdir()
    (bdir / "pick.py").write_text(PICK)
    (bdir / "spec.json").write_text(json.dumps({"benchmark": "FAKE", "runs": [
        {"name": "pick_v00", "program": "pick.py", "env_name": "pick-fake", "tasks": "0-3", "frames": 1},
        {"name": "noop", "code": "result = 1", "env_name": "reach-fake", "tasks": [0, 1]}]}))
    pool = H.ProgramPool(2, vec_factory=FAKE)
    try:
        summ = H.run_batch(str(bdir / "spec.json"), str(tmp_path / "out"), pool)
    finally:
        pool.close()
    assert summ["runs"]["pick_v00"]["success"] == 4 and summ["runs"]["noop"]["success"] == 0
    assert (tmp_path / "out" / "pick_v00" / "v00" / "sheet.png").exists()
    assert not (tmp_path / "out" / "pick_v00" / "v01" / "sheet.png").exists()     # frames for the first one only
    rows = [json.loads(x) for x in (tmp_path / "out" / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 6 and {r["env_name"] for r in rows} == {"pick-fake", "reach-fake"}


def test_serve_and_send_through_local_dirs(tmp_path):
    import threading
    bdir = tmp_path / "b"
    bdir.mkdir()
    (bdir / "spec.json").write_text(json.dumps({"benchmark": "FAKE", "runs": [
        {"name": "pick", "code": PICK, "env_name": "pick-fake", "tasks": "0-1", "frames": 0}]}))
    inbox, outbox = tmp_path / "inbox", tmp_path / "outbox"
    inbox.mkdir()
    outbox.mkdir()
    pool = H.ProgramPool(1, vec_factory=FAKE)
    th = threading.Thread(target=H.serve, args=(str(inbox), str(outbox), str(tmp_path / "work"), pool, 0.01, 0.2),
                          daemon=True)
    th.start()
    try:
        summ = H.send(str(bdir), str(inbox), str(outbox), str(tmp_path / "dest"), name="b1", wait_s=30, poll_s=0.2)
    finally:
        th.join(timeout=60)
        pool.close()
    assert summ["runs"]["pick"]["success"] == 2
    assert (tmp_path / "dest" / "b1" / "pick" / "v00" / "outcome.json").exists()


# ----------------------------------------------------------------------------- the one-turn RL env

def _bundle(**kw):
    from vlmrl.envs.metaworld_code import make_metaworld_code
    return make_metaworld_code(benchmark="FAKE", vec_factory=FAKE, sampler_factory="vlmrl.harness.fakes:FakeSampler",
                               workers=2, timeout_s=2.0, **kw)


def test_extract_program():
    from vlmrl.envs.metaworld_code import extract_program
    assert extract_program("Plan.\n```python\nmove_by((0, 0, 1))\n```\nDone.") == "move_by((0, 0, 1))"
    assert extract_program("```python\na = 1\n```\n```python\nmove_by((0, 0, 1))\n```") == "move_by((0, 0, 1))"
    assert extract_program("```python\nmove_by((0, 0, 1))\n") == "move_by((0, 0, 1))"     # cut off at max tokens
    assert extract_program("move_by((0, 0, 1))") == "move_by((0, 0, 1))"
    assert extract_program("I would move the hand.") is None


def test_code_env_rollout_and_rewards():
    from vlmrl.rewards import build_reward
    from vlmrl.rollout import rollout
    b = _bundle(library="none")
    env = b.make_vec_env()
    starts = [_state(task=5)] * 4
    replies = [f"```python\n{PICK}\n```", "```python\nx = 1 / 0\n```", "no code here",
               "```python\nobs = get_observation()\nmove_to(obs.object + (0, 0, 3))\n```"]
    try:
        trajs = rollout(lambda convs: replies[:len(convs)], env, b.interface, starts, [0] * 4, b.max_turns)
    finally:
        env.close()
    assert [t.success for t in trajs] == [True, False, False, False]
    assert [t.end_reason for t in trajs] == ["success", "invalid", "invalid", "terminated"]
    assert [t.num_invalid for t in trajs] == [0, 1, 1, 0]
    assert trajs[1].turns[-1].result.info["termination"] == "program_error"
    assert trajs[3].turns[-1].result.obs.extras["mw_obj_dist"] > 0
    sys_prompt = trajs[0].messages[0]["content"][0]["text"]
    assert "move_to(target, grip=None)" in sys_prompt and "Skill library" not in sys_prompt
    assert trajs[0].messages[1]["content"][0]["text"].startswith("Task: Pick up the puck")
    scores = build_reward("pref_mw_obj")([trajs])[0]
    assert scores[0] == max(scores) and min(scores[1], scores[2]) < scores[3]     # invalid replies rank last
    assert build_reward("success")([trajs])[0] == [1.0, 0.0, 0.0, 0.0]


def test_code_env_prompt_carries_the_library(tmp_path):
    lib = tmp_path / "lib.py"
    lib.write_text('def lift(cm=10.0):\n    """Raise the hand by cm."""\n    return move_by((0, 0, cm))\n')
    b = _bundle(library=str(lib))
    p = b.interface.system_prompt(_state())
    assert "Skill library" in p and "lift(cm=10.0)" in p and "Raise the hand by cm." in p
    b2 = _bundle(library=str(lib), library_docs="source")
    assert "return move_by((0, 0, cm))" in b2.interface.system_prompt(_state())


def test_code_env_in_the_trainer_registry():
    from vlmrl.trainer import ENV_REGISTRY, make_env_bundle
    assert "metaworld_code" in ENV_REGISTRY
    b = make_env_bundle("metaworld_code", {"benchmark": "FAKE", "vec_factory": FAKE,
                                           "sampler_factory": "vlmrl.harness.fakes:FakeSampler", "eval_split": "train"})
    s = b.eval_sampler.sample(3, np.random.default_rng(0))
    assert b.max_turns == 1 and len(s) == 3 and all(x["split"] == "train" for x in s)
    assert isinstance(FakeSampler().sample(1, np.random.default_rng(0))[0]["instruction"], str)


def test_campaign_programs_follow_the_rules():
    """The frontier agent's selected programs (examples/aspire_metaworld) and the skill library pass the validator,
    and every library function has a docstring (the prompt shows them)."""
    import ast
    import glob
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", "aspire_metaworld")
    files = sorted(glob.glob(os.path.join(root, "*", "*.py")))
    assert len(files) >= 25
    for f in files:
        H.validate(open(f).read(), f)
    lib = H.load_library("metaworld")
    fns = [n for n in ast.parse(lib).body if isinstance(n, ast.FunctionDef)]
    assert len(fns) >= 6 and all(ast.get_docstring(n) for n in fns)
    doc = H.library_doc(lib)
    assert all(f"{n.name}(" in doc for n in fns)


def test_trainer_loop_with_the_code_env(tmp_path):
    """The GRPO trainer end to end on env=metaworld_code (fake simulator, fake policy): one-turn episodes, eval sets,
    invalid programs ranked last, transcripts with the program's termination."""
    from conftest import FakePolicy
    from vlmrl.trainer import TrainConfig, Trainer
    rng = np.random.default_rng(0)
    progs = [f"```python\n{PICK}\n```", "```python\nmove_by((0, 0, 5))\n```", "```python\nx = 1 / 0\n```", "nothing"]
    pol = FakePolicy(lambda convs: [progs[int(rng.integers(len(progs)))] for _ in convs])
    kw = {"benchmark": "FAKE", "vec_factory": FAKE, "sampler_factory": "vlmrl.harness.fakes:FakeSampler", "workers": 2,
          "library": "metaworld"}
    cfg = TrainConfig(out_dir=str(tmp_path), env="metaworld_code", env_kwargs=kw, steps=2, groups_per_step=2,
                      group_size=4, eval_every=1, eval_episodes=4, log_samples_every=1, max_frames=1,
                      reward="pref_mw_obj", eval_sets={"train_tasks": {"eval_split": "train"},
                                                       "heldout_tasks": {"eval_split": "test"}})
    Trainer(cfg, policy=pol).train()
    lines = [json.loads(x) for x in open(tmp_path / "metrics.jsonl")]
    assert [x["step"] for x in lines] == [0, 1, 2]
    assert 0 < lines[1]["rollout/success"] < 1 and lines[1]["rollout/end_invalid"] > 0
    assert "eval/heldout_tasks/success" in lines[2] and "eval/train_tasks/task/pick-fake/success" in lines[2]
    txt = "\n".join(p.read_text() for p in (tmp_path / "episodes").glob("train_step1*.txt"))
    assert "termination=" in txt and "pick_and_place(" in txt


def test_code_experiment_composes():
    from vlmrl.config import compose
    c = compose(["experiment=metaworld_code_ml10"])
    assert c.env == "metaworld_code" and c.max_frames == 1 and c.reward == "pref_mw_obj"
    assert c.env_kwargs["library"] == "metaworld" and set(c.eval_sets) == {"train_tasks", "heldout_tasks"}
