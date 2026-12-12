"""RL-VLM-F and D&A judge formats (vlmrl.judges) with a scripted stand-in for the VLM server."""
import json
import re
from types import SimpleNamespace as NS

import numpy as np

from vlmrl import judges
from vlmrl.rewards import build_reward, preference_reward


def traj(levels, task="push-v3"):
    """An episode whose frames are flat images of the given grey levels (first observation, then one per turn)."""
    img = lambda v: np.full((8, 8, 3), v, np.uint8)
    turns = [NS(obs=NS(image=img(a)), result=NS(obs=NS(image=img(b)), info={}))
             for a, b in zip(levels[:-1], levels[1:])]
    return NS(start_state={"env_name": task}, turns=turns)


def level(image) -> int:
    return int(np.asarray(image).mean())


class FakeVLM:
    """Answers each prompt kind deterministically from the images' grey levels; records every call."""

    def __init__(self):
        self.calls = []

    def generate(self, convs, max_new_tokens, temperature):
        out = []
        for conv in convs:
            content = conv[0]["content"]
            text = " ".join(c["text"] for c in content if c["type"] == "text")
            imgs = [level(c["image"]) for c in content if c["type"] == "image"]
            self.calls.append(text[:40])
            if "Consider the following two images" in text and "Reply a single line" not in text:
                out.append(f"Image 1 shows level {imgs[0]}. Image 2 shows level {imgs[1]}.")
            elif "Based on the text below" in text:
                a, b = map(int, re.findall(r"level (\d+)", text)[:2])
                out.append("0" if a > b else "1" if b > a else "-1")
            elif "Consider the following two images" in text:            # one stage: analysis + label
                out.append("Some analysis.\n" + ("0" if imgs[0] > imgs[1] else "1" if imgs[1] > imgs[0] else "-1"))
            elif "object recognition" in text:
                out.append('[{"all_objects": ["robot", "puck"], "task_objects": ["puck"]}]')
            elif "scene understanding" in text:
                assert ("puck" in text) == ("following objects" in text)
                out.append("```json\n" + json.dumps([{"description_first_frame": "a", "description_last_frame": "b",
                                                      "descriptions": [f"level {v}" for v in imgs]}]) + "\n```")
            elif "Scene descriptions" in text:
                vals = [int(v) for v in re.findall(r"level (\d+)", text)]
                out.append("<think>hmm</think>" + json.dumps([{"completion state": "x", "progress": vals}]))
            elif "% progress towards that fully completed state (0-100%)" in text:      # naive
                out.append(json.dumps([{"progress": imgs}]))
            else:
                raise AssertionError(text[:200])
        return out


def bound(judge):
    judge.bind(generator=FakeVLM())
    return judge


def test_rlvlmf_goal_and_labels():
    assert judges.rlvlmf_goal("Pick up the ball and dunk it into the basket.") == \
        "to pick up the ball and dunk it into the basket"
    assert [judges.rlvlmf_label(x) for x in ["blah\n0", "text\n1\n", "-1", "Image 2.\n**1**", "</think>unclear"]] == \
        [1.0, 0.0, 0.5, 0.0, 0.5]


def test_json_parsing_tolerates_fences_thinking_and_prose():
    assert judges._json('<think>{"no": 1}</think>Here: ```json\n[{"progress": [1, 2]}]\n```') == [{"progress": [1, 2]}]
    assert judges._json('Sure. [{"progress": [5]}] done') == [{"progress": [5]}]
    assert judges._json("no json here") is None
    assert judges.dna_progress([{"progress": [0, 50, 120]}], 4) == [0.0, 0.5, 1.0, 1.0]
    assert judges.dna_progress({"x": 1}, 3) is None


def test_rlvlmf_two_stage_and_one_stage_rank_by_the_final_frames():
    hi, lo = traj([10, 60]), traj([10, 30])
    for stages in (2, 1):
        j = bound(judges.RLVLMFPreference(stages=stages))
        assert j.compare([(hi, lo), (lo, hi), (hi, hi)]).tolist() == [1.0, 0.0, 0.5]
        assert len(j._g.calls) == 3 * stages


def test_dna_methods_score_final_progress_and_reuse_scores_across_orders():
    hi, lo, none = traj([10, 40, 90]), traj([10, 20, 30]), NS(start_state={}, turns=[])
    for method, calls_per_episode in (("decompose", 2), ("dna", 3), ("naive", 1)):
        j = bound(judges.DnAProgress(method=method))
        assert j.compare([(hi, lo), (lo, none)]).tolist() == [1.0, 0.5]
        n = len(j._g.calls)
        assert n == 2 * calls_per_episode
        assert j.compare([(lo, hi)]).tolist() == [0.0] and len(j._g.calls) == n      # cached: no new calls
        assert j.scores([hi])[0] == 0.9


def test_preference_reward_with_dna_and_registry_names():
    j = bound(judges.DnAProgress(method="decompose"))
    r = preference_reward(j)([[traj([0, 20]), traj([0, 80]), traj([0, 50])]])[0]
    assert r == [0.0, 1.0, 0.5]
    for name in ("pref_rlvlmf", "pref_rlvlmf1", "pref_dna", "pref_dna_decompose", "pref_dna_naive"):
        assert callable(build_reward(name))
