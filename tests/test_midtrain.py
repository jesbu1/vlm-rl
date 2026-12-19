"""Mid-training (docs/training/midtraining.md): data rules, motion rationales, perception targets, the dataset-SFT
corpus (protocol samples identical to behaviour cloning's), the demonstration turn plan and the trainer's SFT mode."""
import importlib.util
import json
import os
import re

import numpy as np
import pytest

from conftest import ROOT, FakePolicy, random_generate
from vlmrl.envs.libero import LiberoConfig, LiberoTextInterface, TaskStarts
from vlmrl.midtrain import perception, reasoning
from vlmrl.midtrain.tasks import HELD_OUT, NEAR_DUPLICATES, check_allowed, training_tasks
from vlmrl.types import Obs, StepResult


def _collector():
    spec = importlib.util.spec_from_file_location("midtrain_collect", os.path.join(ROOT, "scripts",
                                                                                   "midtrain_collect.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------- synthetic scenes
def _ent(key, name, pos, hand, kind="object", contact=False, grasped=False, lift=0.0, phrase=None):
    return {"key": key, "name": name, "phrase": phrase or name, "kind": kind, "pos": list(pos),
            "offset": list(np.asarray(pos, float) - hand), "px": [0.5, 0.6], "box": [0.4, 0.5, 0.6, 0.7],
            "contact": contact, "grasped": grasped, "lift": lift}


def pick_place_facts(hand, bowl, plate, held=False, contact=None, ok=False, lift=0.0):
    hand = np.asarray(hand, float)
    return {"hand": list(hand), "hand_px": [0.5, 0.3], "fingers": 2.0 if held else 8.0,
            "held": "bowl_1" if held else None,
            "entities": [_ent("bowl_1", "bowl", bowl, hand, contact=held if contact is None else contact,
                              grasped=held, lift=lift),
                         _ent("plate_1", "plate", plate, hand)],
            "predicates": [{"pred": "on", "args": ["bowl_1", "plate_1"], "ok": ok}], "success": ok}


def drawer_facts(hand, drawer, contact=False, ok=False):
    hand = np.asarray(hand, float)
    return {"hand": list(hand), "hand_px": [0.5, 0.3], "fingers": 8.0, "held": None,
            "entities": [_ent("cabinet_1_top_region", "cabinet", drawer, hand, kind="region", contact=contact,
                              phrase="top drawer of the cabinet")],
            "predicates": [{"pred": "open", "args": ["cabinet_1_top_region"], "ok": ok}], "success": ok}


BOWL, PLATE = np.array([10.0, 0.0, 0.0]), np.array([-10.0, 0.0, 0.0])


# ----------------------------------------------------------------------------- data rules
def test_training_tasks_and_data_rules():
    tasks = training_tasks()
    assert len(tasks) == 122 and not set(tasks) & (HELD_OUT | NEAR_DUPLICATES)
    assert ("libero_90", 52) not in tasks and ("libero_spatial", 6) in tasks and ("libero_object", 7) not in tasks
    check_allowed("libero_90", 0, 44)
    for bad in [("libero_object", 8, 0), ("libero_spatial", 7, None), ("libero_90", 53, 0), ("libero_spatial", 0, 45),
                ("libero_spatial_swap", 0, 0), ("libero_goal", 1, 49)]:
        with pytest.raises(ValueError):
            check_allowed(*bad)


def test_training_samplers_never_draw_demos_45_to_49():
    assert LiberoConfig().train_demos == 45
    ts = TaskStarts([("libero_spatial", 0)], {"libero_spatial:0": "x"}, "demo", n=45, extra={"facts": True})
    draws = ts.sample(2000, np.random.default_rng(0))
    assert max(d["demo"] for d in draws) == 44 and all(d["facts"] for d in draws)


# ----------------------------------------------------------------------------- motion rationales
@pytest.mark.parametrize("hand,move,closed,kw,phase", [
    ([10, 0, 20], [-15, 0, 0, 1], False, {}, "approach"),         # far from the bowl: get above it
    ([22, 0, 15], [-6, 0, -2, 1], False, {}, "approach"),         # still 6 cm off the bowl after the move
    ([22, 0, 15], [-12, 0, -2, 1], False, {}, "descend"),          # ends over the bowl, going down
    ([10, 0, 10], [0, 0, -8, 1], False, {}, "descend"),            # over it, going down
    ([10, 0, 2], [0, 0, 0, -1], False, {}, "grasp"),
    ([10, 0, 2], [0, 0, 10, -1], True, {"held": True}, "lift"),
    ([10, 0, 12], [-15, 0, 0, -1], True, {"held": True, "lift": 10}, "carry"),
    ([-10, 0, 12], [0, 0, -8, -1], True, {"held": True, "lift": 10}, "lower"),
    ([-10, 0, 4], [0, 0, 0, 1], True, {"held": True, "lift": 3}, "release"),
    ([-10, 0, 4], [0, 0, 8, 1], False, {"ok": True}, "done"),
])
def test_pick_and_place_phases(hand, move, closed, kw, phase):
    bowl = BOWL if not kw.get("held") else np.asarray(hand, float) - [0, 0, 2]
    f = pick_place_facts(hand, bowl, PLATE, **kw)
    assert reasoning.phase(f, np.asarray(move, float), closed)[1] == phase


def test_articulated_phases_and_wording():
    f = drawer_facts([0, 0, 20], [0, 20, 0])
    assert reasoning.phase(f, np.array([0, 10, -5, 1.0]), False)[1] == "reach"
    assert reasoning.phase(drawer_facts([0, 18, 2], [0, 20, 0], contact=True), np.array([0, 0, 0, -1.0]),
                           False)[1] == "grip"
    assert reasoning.phase(drawer_facts([0, 18, 2], [0, 20, 0], contact=True), np.array([0, -10, 0, -1.0]),
                           True)[1] == "actuate"
    text = reasoning.motion_rationale(np.array([0, -10, 0, -1.0]), drawer_facts([0, 18, 2], [0, 20, 0], True), True)
    assert "top drawer of the cabinet" in text and "pull" in text.lower() and "toward the camera" in text


def test_motion_words_name_directions_not_magnitudes():
    rng = np.random.default_rng(0)
    w = reasoning.motion_words([0.2, 0.1, -9.0, 1], closes=False, opens=False, holding=False, rng=rng)
    assert "down" in w and not re.search(r"\d", w)
    w = reasoning.motion_words([8.0, 1.5, 0.0, -1], closes=True, opens=False, holding=False, rng=rng)
    assert w.startswith("Move the hand mostly right, a little away from the camera") and "close" in w
    w = reasoning.motion_words([5.0, -4.0, 0.0, -1], closes=False, opens=False, holding=True, rng=rng)
    assert "right and toward the camera" in w and ("closed" in w or "holding" in w)
    assert "Keep the hand" in reasoning.motion_words([0.3, 0, 0, 1], False, True, True, rng) or \
        "Hold the hand" in reasoning.motion_words([0.3, 0, 0, 1], False, True, True, rng)


def test_rationale_is_three_sentences_deterministic_and_grounded():
    f = pick_place_facts([10, 0, 12], BOWL, PLATE)
    a = np.array([0, 0, -9, 1.0])
    t1 = reasoning.motion_rationale(a, f, False, seed=3)
    assert t1 == reasoning.motion_rationale(a, f, False, seed=3)
    assert len(re.findall(r"[.!?](?=\s|$)", t1)) == 3 and "bowl" in t1 and "{" not in t1
    texts = {reasoning.motion_rationale(a, f, False, seed=s) for s in range(20)}
    assert len(texts) > 1                                            # several phrasings
    assert reasoning.relation([12, 0, -5]) == "about 13 cm away: to the right and below"
    assert reasoning.relation([0.5, 0, 0]) == "right at the gripper"


def test_subgoals():
    assert reasoning.subgoal(pick_place_facts([10, 0, 20], BOWL, PLATE), [0, 0, -5, 1], False) == "pick up the bowl"
    held = pick_place_facts([10, 0, 12], [10, 0, 10], PLATE, held=True, lift=10)
    assert reasoning.subgoal(held, [-15, 0, 0, -1], True) == "put the bowl on the plate"
    assert reasoning.subgoal(drawer_facts([0, 0, 20], [0, 20, 0]), [0, 5, 0, 1], False) == \
        "open the top drawer of the cabinet"
    assert reasoning.subgoal(pick_place_facts([0, 0, 9], PLATE, PLATE, ok=True), [0, 0, 5, 1], False) == \
        "the task is done"


def test_interface_motion_reason_mode():
    itf = LiberoTextInterface(object_text=True, reason="motion")
    assert "three short sentences" in itf.system_prompt({"instruction": "put the bowl on the plate"})
    f = pick_place_facts([10, 0, 12], BOWL, PLATE)
    obs = Obs(image=np.zeros((4, 4, 3), np.uint8), state=np.array([10, 0, 12, 1.0]),
              extras={"facts": f, "grip": -1.0, "instruction": "x", "steps": 3, "objects": []})
    reply = itf.expert_reply(np.array([0, 0, -9, 1.0]), obs)
    assert reply.split("\n")[-1] == '{"dx": 0.0, "dy": 0.0, "dz": -9.0, "grip": "open"}'
    assert np.allclose(itf.parse_action(reply), [0, 0, -9, 1])
    no_facts = Obs(image=obs.image, state=obs.state, extras={"objects": []})
    assert itf.expert_reply(np.array([0, 0, -9, 1.0]), no_facts).startswith("The gripper is open")


# ----------------------------------------------------------------------------- perception
def test_perception_questions():
    rng = np.random.default_rng(0)
    f = pick_place_facts([10, 0, 12], [10, 0, 10], PLATE, held=True, lift=8)
    q, a = perception.question("point", f, "put the bowl on the plate", None, True, rng)
    p = json.loads(a)[0]
    assert "point_2d" in p and all(0 <= v <= 1000 for v in p["point_2d"]) and p["label"] in ("bowl", "plate")
    q, a = perception.question("box", f, "x", None, True, rng)
    b = json.loads(a)[0]["bbox_2d"]
    assert b == [400, 500, 600, 700]
    assert json.loads(perception.question("gripper", f, "x", None, True, rng)[1])[0]["point_2d"] == [500, 300]
    answers = {perception.question("holding", f, "x", None, True, np.random.default_rng(s))[1] for s in range(20)}
    assert answers == {"Yes.", "No."}                                       # balanced when both exist
    q, a = perception.question("relation", f, "x", None, True, rng)
    assert q.startswith("Is the bowl on the plate?") and a == "No."
    assert perception.question("subgoal", f, "x", [-15, 0, 0, -1], True, rng)[1] == "Put the bowl on the plate."
    assert perception.question("subgoal", f, "x", None, True, rng) is None   # a final frame has no next move
    assert perception.question("success", f, "x", None, True, rng)[1] == "No."


# ----------------------------------------------------------------------------- the demonstration turn plan
def test_demo_plan_follows_the_recorded_path():
    from vlmrl.flexpi.libero_sim import demo_plan
    T = 120
    ee = np.zeros((T, 3))
    ee[:60, 0] = np.linspace(0, 0.30, 60)                     # 30 cm right, then down 10 cm with the gripper closed
    ee[60:, 0] = 0.30
    ee[60:, 2] = -np.linspace(0, 0.10, 60)
    g = np.where(np.arange(T) >= 60, 1.0, -1.0)
    pl = demo_plan(ee, g)
    assert pl[0][0] == 0 and all(a[3] == b[0] for a, b in zip(pl[:-1], pl[1:]))   # each turn starts where one ends
    assert all(np.linalg.norm(d) <= 0.15 + 1e-9 for _, d, _, _ in pl)
    assert np.allclose(sum(d for _, d, _, _ in pl), ee[pl[-1][3]] - ee[0])
    assert pl[-1][3] >= T - 2
    assert [q for _, _, q, i in pl if i <= 60] and all(q == 1.0 for _, _, q, i in pl if i > 60)


# ----------------------------------------------------------------------------- corpus: identical to behaviour cloning
class _ScriptedEnv:
    """Replays fixed observations (one list per slot) whatever the actions."""

    def __init__(self, eps):
        self.eps = eps

    def reset(self, starts):
        self.t = [0] * len(starts)
        return [self.eps[i][0] for i in range(len(starts))]

    def step(self, ids, actions):
        out = []
        for i in ids:
            self.t[i] += 1
            last = self.t[i] == len(self.eps[i]) - 1
            out.append(StepResult(obs=self.eps[i][self.t[i]], reward=float(last), terminated=last,
                                  info={"success": last}))
        return out

    def close(self):
        pass


def _episode(rng, n=4):
    """A pick-and-place episode's observations (with facts) and the expert's moves."""
    hands = [np.array([10, 0, 20.0]), np.array([10, 0, 4.0]), np.array([10, 0, 4.0]), np.array([10, 0, 14.0]),
             np.array([-10, 0, 14.0])][:n + 1]
    moves = [np.r_[hands[i + 1] - hands[i], -1.0 if i >= 1 else 1.0] for i in range(n)]
    obs = []
    for i, h in enumerate(hands):
        held = i >= 2
        bowl = h - [0, 0, 2] if held else BOWL
        ex = {"moved": (h - hands[i - 1]).tolist() if i else [0.0, 0, 0], "grip": 1.0 if held else -1.0,
              "instruction": "put the bowl on the plate", "steps": 10 * i,
              "objects": [{"name": "bowl", "offset": list(bowl - h)}, {"name": "plate", "offset": list(PLATE - h)}],
              "facts": pick_place_facts(h, bowl, PLATE, held=held, lift=max(0.0, bowl[2]))}
        obs.append(Obs(image=rng.integers(0, 255, (8, 8, 3), dtype=np.uint8), state=np.r_[h, 0.2 if held else 1.0],
                       extras=ex))
    return obs, moves


def _write_shard(tmp_path, eps, name="libero_spatial_0", source="straight", task=("libero_spatial", 0), success=True):
    col = _collector()
    frames, recs = [], []
    for k, (obs, moves) in enumerate(eps):
        cur = [col.obs_record(o, frames) for o in obs]
        recs.append({"source": source, "start": {"suite": task[0], "task_id": task[1], "demo": k,
                                                 "env_name": f"{task[0]}:{task[1]}",
                                                 "instruction": "put the bowl on the plate"},
                     "turns": [{**cur[j], "action": list(moves[j]), "reward": 0.0, "info": {}}
                               for j in range(len(moves))], "final": cur[-1], "success": success,
                     "end": "success"})
    os.makedirs(tmp_path, exist_ok=True)
    col.save(str(tmp_path), name, recs, frames)
    return recs


def _flat(msgs):
    out = []
    for m in msgs:
        for c in m["content"]:
            out.append((m["role"], c["type"], c.get("text") if c["type"] == "text" else np.asarray(c["image"]).tobytes()))
    return out


@pytest.mark.parametrize("reason", ["motion", "none"])
def test_corpus_protocol_samples_equal_behaviour_cloning_samples(tmp_path, reason):
    from vlmrl.midtrain.corpus import Corpus
    from vlmrl.rollout import expert_rollout, to_samples
    rng = np.random.default_rng(0)
    eps = [_episode(rng), _episode(rng)]
    _write_shard(tmp_path / "eps", eps)
    itf = LiberoTextInterface(object_text=True, reason=reason)
    moves = [m for _, m in eps]
    starts = [{"instruction": "put the bowl on the plate", "env_name": "libero_spatial:0"}] * 2
    env = _ScriptedEnv([o for o, _ in eps])
    trajs = expert_rollout(env, itf, lambda env_, k: moves[k][env_.t[k]], starts, [0, 1], max_turns=10,
                           max_images=1)
    ref = to_samples(trajs, max_images=1)
    corpus = Corpus({"episodes": [str(tmp_path / "eps")], "reason": reason})
    got = corpus.build(range(len(corpus)))
    assert len(got) == len(ref) == 8 and corpus.stats["protocol/straight/libero_spatial"] == 8
    for a, b in zip(got, ref):
        assert _flat(a.messages) == _flat(b.messages) and a.train_msg_idx == b.train_msg_idx == [len(a.messages) - 1]
        assert a.advantage == 1.0
    last = got[-1].messages[-1]["content"][0]["text"]
    assert (len(last.split("\n")) == 2) == (reason == "motion")


def test_corpus_mixes_perception_and_replay_and_enforces_rules(tmp_path):
    from vlmrl.midtrain.corpus import Corpus
    rng = np.random.default_rng(1)
    _write_shard(tmp_path / "eps", [_episode(rng), _episode(rng)])
    _write_shard(tmp_path / "eps", [_episode(rng)], name="libero_goal_0", task=("libero_goal", 0), success=False)
    col = _collector()
    frames = []
    col.obs_record(Obs(image=rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)), frames)
    os.makedirs(tmp_path / "replay")
    col.save(str(tmp_path / "replay"), "vqa", [{"messages": [
        {"role": "user", "content": [{"type": "image", "frame": 0}, {"type": "text", "text": "What color?"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Red."}]}]}], frames)
    c = Corpus({"episodes": [str(tmp_path / "eps")], "perception": 1.0, "replay": [str(tmp_path / "replay")],
                "replay_frac": 0.2, "seed": 0})
    kinds = [it[0] for it in c.items]
    assert kinds.count("protocol") == 8                             # the failed libero_goal episode: no transcript
    assert kinds.count("perception") == 8 and kinds.count("replay") == 4     # 0.2 of the whole corpus
    assert c.stats["episodes/straight"] == 3 and c.stats["episodes_used/straight"] == 2
    samples = c.build(range(len(c)), np.random.default_rng(0))
    per = [s for s in samples if s.meta["kind"] == "perception"]
    assert per and all(s.messages[0]["role"] == "user" and s.messages[0]["content"][0]["type"] == "image"
                       for s in per)
    rep = [s for s in samples if s.meta["kind"] == "replay"]
    assert rep[0].messages[-1]["content"][0]["text"] == "Red."
    only = Corpus({"episodes": [str(tmp_path / "eps")], "tasks": ["libero_goal:0"], "success_only": False})
    assert len(only) == 4 and {it[2] for it in only.items} == {0}
    _write_shard(tmp_path / "bad", [_episode(rng)], name="libero_object_8", task=("libero_object", 8))
    with pytest.raises(ValueError):                                  # a held-out task in the data is refused
        Corpus({"episodes": [str(tmp_path / "bad")]})


# ----------------------------------------------------------------------------- the trainer's dataset-SFT mode
class _SFTPolicy(FakePolicy):
    loaded = None

    def load_adapter_weights(self, path):
        self.loaded = path


def test_dataset_sft_runs_one_pass_logs_saves_and_resumes(tmp_path):
    from vlmrl.trainer import TrainConfig, Trainer, make_env_bundle
    rng = np.random.default_rng(2)
    _write_shard(tmp_path / "eps", [_episode(rng) for _ in range(8)])          # 32 protocol samples
    sft = {"episodes": [str(tmp_path / "eps")], "perception": 0.5}
    cfg = TrainConfig(env="none", out_dir=str(tmp_path / "run"), steps=0, eval_every=0, log_samples_every=0,
                      save_every=0, lr=0.1, sft=sft, sft_steps=-1, sft_batch=8, sft_lr=0.05, sft_lr_end=0.1)
    tr = Trainer(cfg, policy=_SFTPolicy(random_generate(0)), bundle=make_env_bundle("none", {}))
    tr.train()
    rows = [json.loads(line) for line in open(tmp_path / "run" / "sft_metrics.jsonl")]
    assert [r["step"] for r in rows] == [1, 2, 3, 4, 5, 6]                     # 48 items / 8: one pass
    assert rows[0]["sft/lr"] == pytest.approx(0.05) and rows[-1]["sft/lr"] == pytest.approx(0.005)
    assert 0 < rows[0]["sft/frac_perception"] < 1
    assert tr.policy.saved == [f"{tmp_path}/run/ckpt_sft"] and tr._lr_base is None
    data = json.load(open(tmp_path / "run" / "sft_data.json"))
    assert data["items"] == 48 and data["protocol/straight/libero_spatial"] == 32
    # 30 steps: a resume point at 25; a restarted run continues there
    cfg2 = TrainConfig(**{**cfg.__dict__, "out_dir": str(tmp_path / "run2"), "sft_steps": 30})
    Trainer(cfg2, policy=_SFTPolicy(random_generate(0)), bundle=make_env_bundle("none", {})).train()
    Trainer(cfg2, policy=_SFTPolicy(random_generate(0)), bundle=make_env_bundle("none", {})).train()
    steps = [json.loads(line)["step"] for line in open(tmp_path / "run2" / "sft_metrics.jsonl")]
    assert steps == list(range(1, 31)) + list(range(26, 31))
    # the stop file: stopped after the current step with its resume state, no ckpt_sft; a relaunch finishes the pass
    stop = tmp_path / "STOP"
    stop.write_text("")
    cfg4 = TrainConfig(**{**cfg.__dict__, "out_dir": str(tmp_path / "run4"), "stop_file": str(stop)})
    t4 = Trainer(cfg4, policy=_SFTPolicy(random_generate(0)), bundle=make_env_bundle("none", {}))
    t4.train()
    assert t4.policy.saved == [] and (tmp_path / "run4" / "resume_sft" / "state.pt").exists()
    stop.unlink()
    Trainer(cfg4, policy=_SFTPolicy(random_generate(0)), bundle=make_env_bundle("none", {})).train()
    steps = [json.loads(line)["step"] for line in open(tmp_path / "run4" / "sft_metrics.jsonl")]
    assert steps == [1, 2, 3, 4, 5, 6]
    # a run whose ckpt_sft exists loads it and skips SFT
    done = tmp_path / "run3" / "ckpt_sft"
    os.makedirs(done)
    (done / "adapter_model.safetensors").write_bytes(b"")
    tr3 = Trainer(TrainConfig(**{**cfg.__dict__, "out_dir": str(tmp_path / "run3")}),
                  policy=_SFTPolicy(random_generate(0)), bundle=make_env_bundle("none", {}))
    assert tr3.dataset_sft() == {} and tr3.policy.loaded == str(done)


@pytest.mark.slow
def test_dataset_sft_on_a_real_vlm(tiny_vlm, tmp_path):
    """Corpus samples (system prompt, text history, the current image; perception questions) through a real
    processor and model: a finite loss on the replies only, and the adapter moves."""
    import torch
    from vlmrl.midtrain.corpus import Corpus
    from vlmrl.trainer import TrainConfig, Trainer, make_env_bundle
    rng = np.random.default_rng(3)
    _write_shard(tmp_path / "eps", [_episode(rng)])
    corpus = Corpus({"episodes": [str(tmp_path / "eps")], "perception": 1.0})
    samples = corpus.build(range(len(corpus)), np.random.default_rng(0))
    assert {s.meta["kind"] for s in samples} == {"protocol", "perception"}
    cfg = TrainConfig(model="x", env="none", out_dir=str(tmp_path / "run"), lr=1e-3, eval_every=0, steps=0,
                      micro_batch_size=2, loss_agg="traj_mean")
    tr = Trainer(cfg, policy=tiny_vlm, bundle=make_env_bundle("none", {}))
    p = next(p for p in tiny_vlm.model.parameters() if p.requires_grad)
    before = p.detach().clone()
    b = tiny_vlm.build_batch(samples[-1:])
    reply = samples[-1].messages[-1]["content"][0]["text"]
    n_reply = len(tiny_vlm.tokenizer(reply, add_special_tokens=False)["input_ids"])
    assert 0 < float(b["loss_mask"].sum()) <= n_reply + 3                  # only the reply (and its end token)
    m = tr.update_samples(samples)
    assert np.isfinite(m["train/loss"]) and m["train/sequences"] == len(samples)
    assert not torch.equal(before, p.detach())


def test_paraphrased_rationales_are_checked_and_used(tmp_path):
    from vlmrl.midtrain.corpus import Corpus
    spec = importlib.util.spec_from_file_location("midtrain_paraphrase", os.path.join(ROOT, "scripts",
                                                                                      "midtrain_paraphrase.py"))
    pp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pp)
    t = ("The gripper is open and empty; the bowl is about 13 cm away: to the right and below. The bowl has to be "
         "picked up first. Move the hand right and down, with the gripper open.")
    good = ("The open, empty gripper has the bowl about 13 cm away, to its right and below. It must pick up the bowl "
            "first, so the hand goes right and down while the gripper stays open.")
    assert pp.accept(t, good, ["bowl", "plate"])
    assert not pp.accept(t, good.replace("bowl", "cup"), ["bowl"])                  # an entity dropped
    assert not pp.accept(t, good.replace("right and down", "left and down"), ["bowl"])   # a direction changed
    assert not pp.accept(t, good.replace("13 cm", "15 cm"), ["bowl"])              # a new number
    assert not pp.accept(t, good + ' {"dx": 1}', ["bowl"])
    rng = np.random.default_rng(4)
    _write_shard(tmp_path / "eps", [_episode(rng)])
    with open(tmp_path / "eps" / "libero_spatial_0.para.jsonl", "w") as f:
        f.write(json.dumps({"record": 0, "para": [None, "A rewritten note. Second sentence.", None, None]}) + "\n")
    plain = Corpus({"episodes": [str(tmp_path / "eps")]}).build(range(4))
    para = Corpus({"episodes": [str(tmp_path / "eps")], "paraphrase": True}).build(range(4))
    reply = lambda s: s.messages[-1]["content"][0]["text"]
    assert reply(para[1]).startswith("A rewritten note.") and reply(para[1]) != reply(plain[1])
    assert reply(para[1]).split("\n")[-1] == reply(plain[1]).split("\n")[-1]       # the same JSON move
    assert reply(para[0]) == reply(plain[0]) and reply(para[2]) == reply(plain[2])
    hist = [m["content"][0]["text"] for m in para[3].messages if m["role"] == "assistant"]
    assert hist[1].startswith("A rewritten note.")                                    # earlier turns use it too


def test_fold_system_for_templates_without_a_system_role():
    from vlmrl.policy import fold_system
    m = [{"role": "system", "content": [{"type": "text", "text": "Rules."}]},
         {"role": "user", "content": [{"type": "image", "image": None}, {"type": "text", "text": "Move:"}]},
         {"role": "assistant", "content": [{"type": "text", "text": "{}"}]}]
    f = fold_system(m)
    assert [x["role"] for x in f] == ["user", "assistant"]
    assert f[0]["content"][0]["text"] == "Rules.\n\n" and f[0]["content"][1]["type"] == "image"
    assert m[1]["content"][0]["type"] == "image"                  # the input is not modified
    assert fold_system(m[1:]) == m[1:]


def test_locate_mode_points_at_the_next_goal_entity():
    from vlmrl.trainer import point_error
    from vlmrl.types import Trajectory, Turn
    itf = LiberoTextInterface(reason="locate")
    assert "point_2d" in itf.system_prompt({"instruction": "x"}) and itf.states_point
    free = pick_place_facts([10, 0, 20], BOWL, PLATE)
    free["entities"][0]["px"], free["entities"][1]["px"] = [0.25, 0.5], [0.75, 0.6]
    obs = Obs(image=np.zeros((4, 4, 3), np.uint8), state=np.array([10, 0, 20, 1.0]),
              extras={"facts": free, "grip": -1.0})
    reply = itf.expert_reply(np.array([0, 0, -8, 1.0]), obs)
    first, move = reply.split("\n")
    assert json.loads(first) == {"point_2d": [250, 500], "label": "bowl"}           # the object, not yet held
    assert np.allclose(itf.parse_action(reply), [0, 0, -8, 1]) and itf.point_estimate(reply) == (0.25, 0.5)
    held = pick_place_facts([10, 0, 12], [10, 0, 10], PLATE, held=True, lift=8)
    held["entities"][1]["px"] = [0.75, 0.6]
    hobs = Obs(image=obs.image, state=np.array([10, 0, 12, 0.3]), extras={"facts": held, "grip": 1.0})
    assert json.loads(itf.expert_reply(np.array([-15, 0, 0, -1.0]), hobs).split("\n")[0])["label"] == "plate"
    assert itf.expert_reply(np.array([0, 0, -8, 1.0]), Obs(image=obs.image, state=obs.state, extras={})) == \
        '{"dx": 0.0, "dy": 0.0, "dz": -8.0, "grip": "open"}'               # no facts: the bare move
    res = StepResult(obs=obs, reward=0.0, terminated=True, info={})
    tr = Trajectory(group_id=0, start_state={}, turns=[
        Turn(obs=obs, response='{"point_2d": [260, 520]}\n{"dx": 0}', action=None, result=res),
        Turn(obs=hobs, response='{"dx": 0}', action=None, result=res)])
    m = point_error([tr], itf, "eval")
    assert m["eval/point_missing_frac"] == 0.5 and m["eval/point_err"] == pytest.approx(np.hypot(0.01, 0.02))
    assert m["eval/point_in_box"] == 0.0                                     # the synthetic box is elsewhere
    assert point_error([tr], LiberoTextInterface(), "eval") == {}


def test_an_unclosed_final_reply_gets_the_end_of_turn_token():
    """Molmo3's chat template writes '<|im_end|>' only when the next user turn opens: a trained final reply must get
    it appended, or the model never learns to stop. Templates that close the turn are left alone."""
    import types
    from vlmrl.policy import HFPolicy, close_last_reply

    class Tok:
        eos_token_id = 7

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [7 if w == "<end>" else 1 for w in text.replace("<end>", " <end> ").split()]}

        def decode(self, ids):
            return "<end>" if list(ids) == [7] else "?"

    def fake(closes):
        def tpl(conv, add_generation_prompt=False, tokenize=False, **kw):
            out = ""
            for i, m in enumerate(conv):
                t = "".join(c["text"] for c in m["content"] if c.get("type") == "text")
                if m["role"] == "user":
                    out += (" <end> " if i else "") + "U " + t
                else:
                    out += " A " + t + (" <end> " if closes else "")
            return out
        return types.SimpleNamespace(processor=types.SimpleNamespace(apply_chat_template=tpl), tokenizer=Tok(),
                                     chat_template_kwargs={}, stop_ids={7},
                                     model=types.SimpleNamespace(generation_config=None))
    assert HFPolicy._unclosed_reply_suffix(fake(True)) == ""
    assert HFPolicy._unclosed_reply_suffix(fake(False)) == "<end>"
    m = [{"role": "user", "content": [{"type": "text", "text": "go"}]},
         {"role": "assistant", "content": [{"type": "text", "text": "{}"}, {"type": "image", "image": None}]}]
    c = close_last_reply(m, "<end>")
    assert c[-1]["content"][0]["text"] == "{}<end>" and m[-1]["content"][0]["text"] == "{}"
    assert close_last_reply(m[:1], "<end>") == m[:1] and close_last_reply(m, "") is m


def test_episode_weighting_gives_every_episode_the_same_total_weight(tmp_path):
    from vlmrl.midtrain.corpus import Corpus
    rng = np.random.default_rng(5)
    _write_shard(tmp_path / "eps", [_episode(rng, n=4), _episode(rng, n=2)])
    per_turn = Corpus({"episodes": [str(tmp_path / "eps")]}).build(range(6))
    assert all(s.advantage == 1.0 for s in per_turn)
    c = Corpus({"episodes": [str(tmp_path / "eps")], "weighting": "episode"})
    w = [s.advantage for s in c.build(range(len(c)))]
    assert c.mean_len == 3.0 and w == [0.75] * 4 + [1.5] * 2       # 4 x 0.75 == 2 x 1.5: equal per episode
    with pytest.raises(AssertionError):
        Corpus({"episodes": [str(tmp_path / "eps")], "weighting": "token"})


def test_a_wandb_outage_at_init_does_not_kill_the_run(tmp_path, monkeypatch):
    wandb = pytest.importorskip("wandb")
    from vlmrl.trainer import TrainConfig, Trainer, make_env_bundle

    def broken(**kw):
        raise RuntimeError("HTTP 500: An internal error occurred")
    monkeypatch.setattr(wandb, "init", broken)
    monkeypatch.setattr(wandb, "teardown", lambda: None)
    rng = np.random.default_rng(6)
    _write_shard(tmp_path / "eps", [_episode(rng)])
    cfg = TrainConfig(env="none", out_dir=str(tmp_path / "run"), steps=0, eval_every=0, log_samples_every=0,
                      save_every=0, lr=0.1, sft={"episodes": [str(tmp_path / "eps")]}, sft_steps=2, sft_batch=2,
                      wandb_project="p")
    tr = Trainer(cfg, policy=_SFTPolicy(random_generate(0)), bundle=make_env_bundle("none", {}))
    assert tr.wandb is None
    tr.train()
    assert len(open(tmp_path / "run" / "sft_metrics.jsonl").readlines()) == 2


def _missed_grasp_episode(rng):
    """Approach, close beside the bowl (it stays on the table), 'carry' nothing to the plate and open there."""
    hands = [np.array([10, 0, 20.0]), np.array([13, 0, 4.0]), np.array([13, 0, 4.0]), np.array([13, 0, 14.0]),
             np.array([-10, 0, 14.0]), np.array([-10, 0, 14.0])]
    grips = [-1.0, -1.0, 1.0, 1.0, -1.0, -1.0]                     # commanded: closed at turns 2 and 3
    moves = [np.r_[hands[1] - hands[0], 1.0], np.r_[0, 0, 0, -1.0], np.r_[0, 0, 10, -1.0], np.r_[-23, 0, 0, 1.0],
             np.r_[0, 0, 5, 1.0]]
    obs = []
    for h, g in zip(hands, grips):
        ex = {"moved": [0.0, 0, 0], "grip": g, "instruction": "put the bowl on the plate", "steps": 1,
              "objects": [{"name": "bowl", "offset": list(BOWL - h)}, {"name": "plate", "offset": list(PLATE - h)}],
              "facts": pick_place_facts(h, BOWL, PLATE, held=False, contact=False, lift=0.0)}
        obs.append(Obs(image=rng.integers(0, 255, (8, 8, 3), dtype=np.uint8), state=np.r_[h, 0.2 if g > 0 else 1.0],
                       extras=ex))
    return obs, moves


def test_recovery_labels_after_a_missed_grasp(tmp_path):
    from vlmrl.midtrain.corpus import Corpus
    from vlmrl.midtrain.recovery import missed_grasp_turns, recovery_action
    rng = np.random.default_rng(7)
    recs = _write_shard(tmp_path / "eps", [_missed_grasp_episode(rng)], success=False)
    turns = missed_grasp_turns(recs[0])
    assert [t for t, _ in turns] == [2, 3, 4]                       # after the close at turn 1 missed
    assert np.allclose(turns[0][1], [0, 0, 5, 1]) and np.allclose(turns[1][1], [0, 0, 5, 1])
    a = turns[2][1]                                                  # open and empty at the plate: back over the bowl
    assert a[3] == 1.0 and a[0] > 0 and np.linalg.norm(a[:3]) <= 15.0 + 1e-6
    held = pick_place_facts([10, 0, 12], [10, 0, 10], PLATE, held=True)
    assert recovery_action(held, True) is None                      # holding: nothing to recover
    good = _write_shard(tmp_path / "ok", [_episode(rng)])
    assert missed_grasp_turns(good[0]) == []                         # a clean grasp is no miss
    c = Corpus({"episodes": [str(tmp_path / "eps"), str(tmp_path / "ok")], "recovery": 1.0, "seed": 0})
    rec = [i for i, it in enumerate(c.items) if it[0] == "recovery"]
    assert len(rec) == 4 and c.stats["recovery_candidates"] == 3     # 1.0 per protocol turn (4), from 3 candidates
    replies = [s.messages[-1]["content"][0]["text"] for s in c.build(rec)]
    assert all(np.isclose(LiberoTextInterface().parse_action(r)[3], 1.0) for r in replies)   # open, every one
    reopen = [r for r in replies if "closed but empty" in r]
    assert reopen and all(re.search("open again|must open", r) and "then open the" in r for r in reopen)  # truthful


def test_rationale_faithfulness_counts_hidden_misses():
    from vlmrl.trainer import rationale_faithfulness
    from vlmrl.types import Trajectory, Turn
    itf = LiberoTextInterface(reason="motion")
    empty = Obs(image=None, state=None, extras={"facts": pick_place_facts([0, 0, 10], BOWL, PLATE)})
    held = Obs(image=None, state=None, extras={"facts": pick_place_facts([0, 0, 10], [0, 0, 8], PLATE, held=True)})
    res = StepResult(obs=empty, reward=0.0, terminated=True, info={})
    claim = "The gripper is closed on the bowl, off the table. Carry it.\n{}"
    plain = "The gripper is open and empty.\n{}"
    tr = Trajectory(group_id=0, start_state={}, turns=[Turn(obs=empty, response=claim, action=None, result=res),
                                                         Turn(obs=empty, response=plain, action=None, result=res),
                                                         Turn(obs=held, response=plain, action=None, result=res)])
    m = rationale_faithfulness([tr], itf, "eval")
    assert m["eval/claims_hold_when_empty"] == 0.5 and m["eval/denies_hold_when_held"] == 1.0
    assert rationale_faithfulness([tr], LiberoTextInterface(), "eval") == {}


def test_when_needed_reasons_from_the_facts_at_decision_points():
    """``reason=when_needed`` with scene facts: the facts' rationale (``motion``'s) at the episode's start, a grip
    change or a stall, a bare move otherwise; its faithfulness counts only the replies that reason."""
    from vlmrl.trainer import rationale_faithfulness
    from vlmrl.types import Trajectory, Turn
    wn, mo = LiberoTextInterface(reason="when_needed"), LiberoTextInterface(reason="motion")
    ex = {"facts": pick_place_facts([0, 0, 10], BOWL, PLATE), "grip": -1.0, "instruction": "put the bowl on the plate"}
    start = Obs(image=None, state=np.array([0, 0, 0, 1.0]), extras={**ex, "moved": None, "steps": 0})
    mid = Obs(image=None, state=np.array([0, 0, 0, 1.0]), extras={**ex, "moved": np.array([4.0, 0, 0]), "steps": 3})
    move, close = np.array([8.0, 0.0, -6.0, 1.0]), np.array([0.0, 0.0, 0.0, -1.0])
    r = wn.expert_reply(move, start)
    assert r == mo.expert_reply(move, start) and r.endswith("\n" + wn.format_action(move))
    assert wn.expert_reply(move, mid) == wn.format_action(move)                   # progress, same grip: no reason
    assert wn.expert_reply(close, mid) == mo.expert_reply(close, mid)             # a grip change: the facts' reason
    res = StepResult(obs=start, reward=0.0, terminated=True, info={})
    claim = "The gripper is closed on the bowl, off the table. Carry it.\n{}"
    tr = Trajectory(group_id=0, start_state={}, turns=[Turn(obs=start, response=claim, action=None, result=res),
                                                         Turn(obs=mid, response="{}", action=None, result=res)])
    m = rationale_faithfulness([tr], wn, "rollout")
    assert m["rollout/empty_turns"] == 1.0 and m["rollout/claims_hold_when_empty"] == 1.0


def test_faithfulness_penalty_charges_contradicting_rationales():
    """``faithfulness_penalty``: -0.05 per turn whose rationale contradicts the facts (a hold claimed while empty,
    denied while held), at most -0.25 per episode; bare moves (``when_needed``) and non-reasoning interfaces cost
    nothing; it agrees with the metric's count and needs the trainer's interface binding."""
    from vlmrl.rewards import FaithfulnessPenalty, bind_reward, build_reward
    from vlmrl.trainer import rationale_faithfulness
    from vlmrl.types import Trajectory, Turn
    empty = Obs(image=None, state=None, extras={"facts": pick_place_facts([0, 0, 10], BOWL, PLATE)})
    held = Obs(image=None, state=None, extras={"facts": pick_place_facts([0, 0, 10], [0, 0, 8], PLATE, held=True)})
    res = StepResult(obs=empty, reward=1.0, terminated=True, info={"goal_progress": 0.4, "success": True})
    claim = "The gripper is closed on the bowl, off the table. Carry it.\n{}"
    plain = "The gripper is open and empty; the bowl is ahead.\n{}"

    def traj(*turns):
        return Trajectory(group_id=0, start_state={}, turns=[Turn(obs=o, response=r, action=None, result=res)
                                                             for o, r in turns])
    lies = traj((empty, claim), (empty, plain), (held, plain), (held, claim), (empty, "{}"))   # 2 contradictions
    honest = traj((empty, plain), (held, claim))
    many = traj(*[(empty, claim)] * 7)                                                          # 7: capped
    wn = LiberoTextInterface(reason="when_needed")
    fn = build_reward("success+0.25*goal_progress+faithfulness_penalty")
    with pytest.raises(RuntimeError):
        fn([[lies]])                                                    # unbound: no reasoning mode known
    bind_reward(fn, generator=None, interface=wn)
    (a, b, c), = fn([[lies, honest, many]])
    assert np.isclose(a, 1.0 + 0.1 - 0.10) and np.isclose(b, 1.1) and np.isclose(c, 1.1 - 0.25)
    m = rationale_faithfulness([lies], wn, "rollout")
    assert m["rollout/contradicting_turns"] == 2.0 and m["rollout/claims_hold_when_empty"] == 0.5
    mo = FaithfulnessPenalty()
    bind_reward(mo, interface=LiberoTextInterface(reason="motion"))
    assert np.isclose(mo([[lies]])[0][0], -0.10)                       # "{}" claims nothing, empty: no contradiction
    off = FaithfulnessPenalty()
    bind_reward(off, interface=LiberoTextInterface())                  # answer only: nothing is checked
    assert off([[lies, many]]) == [[0.0, 0.0]]


def test_null_env_refuses_rollouts():
    from vlmrl.trainer import make_env_bundle
    b = make_env_bundle("none", {})
    assert b.eval_sampler.sample(4, None) == []
    with pytest.raises(RuntimeError):
        b.make_vec_env().reset([{}])


def test_facts_names_and_entity_lines():
    from vlmrl.flexpi.facts import describe, readable
    from vlmrl.flexpi.server import entity_objects
    assert readable("akita_black_bowl_1") == "akita black bowl" and readable("basket_1_contain_region") == "basket"
    assert describe("wooden_cabinet_1_top_region") == "top drawer of the wooden cabinet"
    assert describe("flat_stove_1_cook_region") == "flat stove" and describe("microwave_1") == "microwave"
    lines = entity_objects([("plate_1", np.array([0.1, 0.0, 0.0])), ("plate_1", np.zeros(3)),
                            ("flat_stove_1", np.array([0.0, 0.0, 0.1]))], np.zeros(3))
    assert [x["name"] for x in lines] == ["plate", "flat stove"]
    assert np.allclose(lines[0]["offset"], [0.0, -10.0, 0.0]) and np.allclose(lines[1]["offset"], [0, 0, 10.0])


def test_forgetting_benchmark_scoring():
    spec = importlib.util.spec_from_file_location("midtrain_forgetting", os.path.join(ROOT, "scripts",
                                                                                      "midtrain_forgetting.py"))
    fg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fg)
    cv = {"bench": "cvbench", "task": "Count", "type": "2D", "source": "ADE20K", "answer": "(C)"}
    assert fg.score(cv, "(C) 1") and fg.score(cv, "C") and not fg.score(cv, "The answer is (B).")
    assert fg.score(cv, "Answer: C") and fg.score(cv, "answer is C.") and not fg.score(cv, "Answer: A")
    assert fg.letter("A bowl is on the table.") is None                      # an article is not an answer
    rel = {**cv, "task": "Relation", "prompt": "Is the cabinet above or below the flowers?\n(A) above\n(B) below",
           "answer": "(B)"}
    assert fg.score(rel, "The cabinet is below the flowers.")                 # narrated: the one option it names
    assert not fg.score(rel, "It is above, not below.") and not fg.score(rel, "The cabinet is above the flowers.")
    yn = {"bench": "robospatial", "task": "configuration", "answer": "Yes"}
    assert fg.score(yn, "Yes, it is.") and not fg.score(yn, "no")
    mask = np.zeros((10, 20), np.uint8)
    mask[5:, :10] = 255
    ctx = {"bench": "robospatial", "task": "context"}
    assert fg.score(ctx, "[(0.2, 0.8), (0.9, 0.1)]", mask) and not fg.score(ctx, "[(0.9, 0.1)]", mask)
    assert fg.score(ctx, '[{"point_2d": [200, 800]}]', mask)                     # 0-1000 coordinates
    assert fg.score(ctx, "[(0.2, 0.8)]", np.stack([mask] * 3, -1))                # the mask as a decoded RGB frame
    rows = [{**cv, "ok": True}, {**cv, "source": "COCO", "ok": False},
            {"bench": "cvbench", "task": "Depth", "type": "3D", "source": "Omni3D", "ok": True},
            {**yn, "ok": True}, {"bench": "robospatial", "task": "compatibility", "ok": False}, {**ctx, "ok": True}]
    s = fg.summarize(rows)
    assert s["cvbench/score"] == pytest.approx((0.5 + 1.0) / 2) and s["robospatial/mean"] == pytest.approx(2 / 3)
    assert s["n/cvbench/Count"] == 2
