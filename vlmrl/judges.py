"""VLM judges for rollouts (imagined by a world model, or real), in the formats of published VLM reward models. Both
run on the trainer's rollout server (``bind_reward(reward_fn, generator=...)``), with the base model by default.

* ``RLVLMFPreference``: RL-VLM-F (Wang et al., 2024, https://rlvlmf2024.github.io; templates from the paper's code,
  ``prompt.py``). The VLM sees the two final frames. Stage 1: it says what each image shows and whether they differ in
  achieving the goal (free text). Stage 2: from that text alone it answers 0 (image 1 better), 1 (image 2 better) or
  -1 (no difference / unsure). ``stages=1``: analysis and label in one reply.
* ``DnAProgress``: D&A, "Decoupling Description and Assessment" (Memmel et al., 2026, https://weirdlabuw.github.io/dna;
  prompts from https://github.com/memmelma/dna, MIT license). The VLM sees the whole episode, one frame per turn. It
  first describes every frame without being told the task (so it cannot talk itself into progress that is not there),
  then scores per-frame progress (0-100) against the task from the descriptions alone. ``method="dna"`` grounds the
  objects first and describes them; ``"decompose"`` describes without grounding; ``"naive"`` scores the frames
  directly. An episode's score is its final frame's progress; a pair is decided by the scores.
"""
from __future__ import annotations

import copy
import json
import re

import numpy as np


def _task(t) -> str:
    s = t.start_state if isinstance(getattr(t, "start_state", None), dict) else {}
    if s.get("instruction"):
        return str(s["instruction"])
    if s.get("env_name"):
        from vlmrl.envs.metaworld import task_text
        return task_text(str(s["env_name"]))
    return "the task in the instruction"


def _final_frame(t):
    for turn in reversed(t.turns):
        img = getattr(getattr(turn, "result", None), "obs", None)
        if img is not None and getattr(img, "image", None) is not None:
            return img.image
    return None


def _frames(t) -> list:
    """The episode's frames: the first observation, then the one after every turn."""
    out = []
    if t.turns and getattr(getattr(t.turns[0], "obs", None), "image", None) is not None:
        out.append(t.turns[0].obs.image)
    for turn in t.turns:
        img = getattr(getattr(getattr(turn, "result", None), "obs", None), "image", None)
        if img is not None:
            out.append(img)
    return out


def _answer(text: str) -> str:
    """The reply after any thinking."""
    text = text or ""
    return text.rsplit("</think>", 1)[-1].strip()


def _json(text: str):
    """The first JSON value in a reply (fenced or bare), or None."""
    text = _answer(text)
    m = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    cands = [m.group(1)] if m else []
    for opener, closer in (("[", "]"), ("{", "}")):
        i, j = text.find(opener), text.rfind(closer)
        if 0 <= i < j:
            cands.append(text[i:j + 1])
    for c in cands:
        try:
            return json.loads(c)
        except (json.JSONDecodeError, ValueError):
            continue
    return None


def _pil(img):
    from PIL import Image
    return Image.fromarray(np.asarray(img))


class _Judge:
    """Binding to a generator (the trainer's rollout server): ``use="base"`` asks its base model (adapters off)."""

    use = "base"

    def bind(self, generator=None, **_):
        if generator is None or getattr(self, "_g", None) is not None:
            return
        g = generator
        if self.use == "base" and hasattr(generator, "base_model"):
            g = copy.copy(generator)
            g.current = generator.base_model
        self._g = g

    def _gen(self, convs, max_new_tokens: int) -> list[str]:
        if getattr(self, "_g", None) is None:
            raise RuntimeError(f"{type(self).__name__} is not bound to a generator (bind_reward(fn, generator=...))")
        return list(self._g.generate(convs, max_new_tokens, 0.0)) if convs else []


# ----------------------------------------------------------------------------------------------------------- RL-VLM-F

RLVLMF_QUERY = """
1. What is shown in Image 1?
2. What is shown in Image 2?
3. The goal is {goal}. Is there any difference between Image 1 and Image 2 in terms of achieving the goal?
"""
RLVLMF_SUMMARY = """
Based on the text below to the questions:
1. What is shown in Image 1?
2. What is shown in Image 2?
3. The goal is {goal}. Is there any difference between Image 1 and Image 2 in terms of achieving the goal?
{analysis}

Is the goal better achieved in Image 1 or Image 2?
Reply a single line of 0 if the goal is better achieved in Image 1, or 1 if it is better achieved in Image 2.
Reply -1 if the text is unsure or there is no difference.
"""
RLVLMF_SINGLE = RLVLMF_QUERY + """
Is the goal better achieved in Image 1 or Image 2?
Reply a single line of 0 if the goal is better achieved in Image 1, or 1 if it is better achieved in Image 2.
Reply -1 if the text is unsure or there is no difference.
"""


def rlvlmf_goal(instruction: str) -> str:
    """RL-VLM-F phrases goals as "to open the drawer": an imperative instruction, lower-cased, without the period."""
    s = instruction.strip().rstrip(".")
    return "to " + s[:1].lower() + s[1:]


def rlvlmf_label(text: str) -> float:
    """P(image 1 is better) from a reply that ends in 0 / 1 / -1 (the last such line; else the last such token)."""
    t = _answer(text)
    lines = re.findall(r"(?m)^\s*\**\s*(-1|0|1)\s*\**\s*\.?\s*$", t)
    tok = lines[-1] if lines else (re.findall(r"(?<![\w.-])(-1|0|1)(?![\w.])", t) or [None])[-1]
    return {"0": 1.0, "1": 0.0}.get(tok, 0.5)


class RLVLMFPreference(_Judge):
    """P(a ends closer to its goal than b) by RL-VLM-F's prompts on the two final frames (a = Image 1)."""

    def __init__(self, use: str = "base", stages: int = 2, analysis_tokens: int = 512):
        assert use in ("base", "policy") and stages in (1, 2), (use, stages)
        self.use, self.stages, self.analysis_tokens = use, stages, analysis_tokens

    def _content(self, fa, fb, text):
        return [{"type": "text", "text": "Consider the following two images:\nImage 1:"},
                {"type": "image", "image": _pil(fa)},
                {"type": "text", "text": "Image 2:"}, {"type": "image", "image": _pil(fb)},
                {"type": "text", "text": text}]

    def compare(self, pairs):
        out = np.full(len(pairs), 0.5)
        jobs = []
        for k, (a, b) in enumerate(pairs):
            fa, fb = _final_frame(a), _final_frame(b)
            if fa is not None and fb is not None:
                jobs.append((k, fa, fb, rlvlmf_goal(_task(a))))
        if not jobs:
            return out
        if self.stages == 1:
            replies = self._gen([[{"role": "user", "content": self._content(fa, fb, RLVLMF_SINGLE.format(goal=g))}]
                                 for _, fa, fb, g in jobs], self.analysis_tokens + 16)
        else:
            analyses = self._gen([[{"role": "user", "content": self._content(fa, fb, RLVLMF_QUERY.format(goal=g))}]
                                  for _, fa, fb, g in jobs], self.analysis_tokens)
            replies = self._gen([[{"role": "user", "content": [{"type": "text", "text": RLVLMF_SUMMARY.format(
                goal=g, analysis=_answer(an))}]}] for (_, _, _, g), an in zip(jobs, analyses)], 16)
        for (k, *_), r in zip(jobs, replies):
            out[k] = rlvlmf_label(r)
        return out


# ---------------------------------------------------------------------------------------------------------------- D&A

DNA_GROUNDING = """\
<role>
You are an expert in object recognition.
</role>

<task>
1. all_objects: list objects that are in the video.
2. are some objects relevant to the following task? Task: "{task}" If yes, list them in task_objects. If no, return an empty list for task_objects.
</task>

<output_format>
Each single object should have a unique idenitifer. Respond with a list of objects in the following JSON format:
[
    {
        "all_objects": [str, str, ...],
        "task_objects": [str, str, ...],
    }
]
</output_format>
"""
DNA_DESCRIBE = """\
<role>
You are an expert in scene understanding. Provide highly detailed descriptions including the robot and state of {what} at each timestep.{motion}
Without looking at the rest of the video, describe the scene in the first and last frame to ground the descriptions.
</role>

<constraints>
- The video may be captured from either a third-person or wrist-mounted (robot POV) camera.
- Do not make any judgement about what the robot is trying to accomplish. The robot is imperfect and might do things that don't make any sense to you.
- Describe the scene as objectively as possible.
</constraints>

<output_format>
Respond with exactly {N} descriptions, where {N} is the number of video frames. There is only one string per frame. in the following JSON format:
[
    {
        "description_first_frame": str,
        "description_last_frame": str,
        "descriptions": [str, str, ...],
    }
]
</output_format>
"""
_DNA_RULES = """\
1. The task text fixes which objects count (category, color, shape, and wording). {evidence} are the only evidence of what is in the environment. Do not "ground" the task by renaming {renamed} to match the task.
2. For each object the task requires, it may be tied only to {tied} that refer to that same entity without contradiction. Do not substitute a different object because it could serve the same role. If {conflict} conflict with the task's description of that object, or no clear referent {exists}, treat that requirement as absent.
3. You may {align} only when {plainly}—not to map task nouns onto other objects.
"""
DNA_PROGRESS = """\
Task:
"{task}"

Scene descriptions:
{description}

""" + _DNA_RULES.format(evidence="Scene descriptions", renamed="scene objects", tied="scene mentions",
                        conflict="attributes in the scene", exists="exists",
                        align="align short paraphrases across timesteps",
                        plainly="they plainly denote the same physical object already present in the scene") + """\
4. If ALL required objects are absent by these rules, the task cannot be completed in this scene: use all 0% progress and explain in "completion state". Otherwise define precisely what the environment would look like if the task were FULLY and COMPLETELY finished (not started, not halfway—entirely done). Reward partial progress if the task is only partially completed and some required objects are present.
5. For each timestep, reason about the % progress towards that fully completed state.
6. Progress is defined as % progress towards the fully completed state. Progress does not have to be monotonic, i.e., the robot can reverse progress.

Respond with a list of {N} progress values (ordered by frame) in the following JSON format:
[
    {
        "completion state": str,
        "progress": [int, int, ...]
    }
]

Before you respond, reflect whether the task is actually fully completed, otherwise adjust the progress values!
"""
DNA_NAIVE = """\
Task:
"{task}"

""" + _DNA_RULES.format(evidence="The video frames", renamed="visible objects", tied="objects visible in the video",
                        conflict="the visual appearance of an object", exists="is visible",
                        align="track the same physical object across frames",
                        plainly="it is plainly the same entity already visible in the video") + """\
4. For each timestep, reason about the % progress towards that fully completed state (0-100%).

Respond with a list of {N} progress values (ordered by frame) in the following JSON format:
[
    {
        "progress": [int, int, ...]
    }
]
"""


def _fill(template: str, **kw) -> str:
    for k, v in kw.items():
        template = template.replace("{" + k + "}", str(v))
    return template


def _video(frames, prompt: str) -> list:
    """Frames as one user turn ("Frame i:" + image each), then the prompt (local VLMs read video as images)."""
    content = []
    for i, f in enumerate(frames):
        content += [{"type": "text", "text": f"Frame {i + 1}:"}, {"type": "image", "image": _pil(f)}]
    return [{"role": "user", "content": content + [{"type": "text", "text": prompt}]}]


def _first(parsed, key):
    items = parsed if isinstance(parsed, list) else [parsed]
    for p in items:
        if isinstance(p, dict) and key in p:
            return p[key]
    return None


def dna_progress(parsed, n: int) -> list[float] | None:
    """Per-frame progress in [0, 1] from a parsed progress reply (None if it has none)."""
    vals = _first(parsed, "progress")
    try:
        vals = [float(v) for v in vals]
    except (TypeError, ValueError):
        return None
    if not vals:
        return None
    vals = vals[:n] + [vals[-1]] * max(0, n - len(vals))
    return [min(1.0, max(0.0, v / 100.0)) for v in vals]


class DnAProgress(_Judge):
    """D&A progress on whole episodes; ``compare`` ranks a pair by the final frame's progress (equal: a tie)."""

    def __init__(self, use: str = "base", method: str = "decompose", max_frames: int = 16, margin: float = 0.0,
                 describe_tokens: int = 2048, progress_tokens: int = 768):
        assert use in ("base", "policy") and method in ("dna", "decompose", "naive"), (use, method)
        self.use, self.method, self.max_frames, self.margin = use, method, max_frames, margin
        self.describe_tokens, self.progress_tokens = describe_tokens, progress_tokens
        self._scores: dict[int, tuple] = {}          # id(trajectory) -> (trajectory, score); both orders reuse it
        self.last_replies: dict[int, dict] = {}      # id(trajectory) -> the replies of each stage (for inspection)

    def _sub(self, frames):
        if len(frames) <= self.max_frames:
            return frames
        idx = np.linspace(0, len(frames) - 1, self.max_frames).round().astype(int)
        return [frames[i] for i in idx]

    def scores(self, trajs) -> list[float | None]:
        todo = [t for t in trajs if id(t) not in self._scores]
        if todo:
            for t, s in zip(todo, self._score(todo)):
                self._scores[id(t)] = (t, s)
        if len(self._scores) > 8192:
            keep = {id(t) for t in trajs}
            self._scores = {k: v for k, v in self._scores.items() if k in keep}
        return [self._scores[id(t)][1] for t in trajs]

    def _score(self, trajs) -> list[float | None]:
        vids = [self._sub(_frames(t)) for t in trajs]
        tasks = [_task(t) for t in trajs]
        ok = [i for i, v in enumerate(vids) if v]
        logs = {i: {} for i in ok}
        if self.method == "naive":
            replies = self._gen([_video(vids[i], _fill(DNA_NAIVE, task=tasks[i], N=len(vids[i]))) for i in ok],
                                self.progress_tokens)
            prog = {i: dna_progress(_json(r), len(vids[i])) for i, r in zip(ok, replies)}
            for i, r in zip(ok, replies):
                logs[i]["progress"] = r
        else:
            objects = {}
            if self.method == "dna":
                grounded = self._gen([_video(vids[i], _fill(DNA_GROUNDING, task=tasks[i])) for i in ok], 512)
                for i, r in zip(ok, grounded):
                    objs = _first(_json(r), "all_objects")
                    objects[i] = objs if isinstance(objs, list) and objs else None
                    logs[i]["grounding"] = r
            prompts = []
            for i in ok:
                what = (f"the following objects {json.dumps(objects[i])}" if objects.get(i) else "all objects in the video")
                motion = " Describe robot motion and distance between robot and objects." if objects.get(i) else ""
                prompts.append(_video(vids[i], _fill(DNA_DESCRIBE, what=what, motion=motion, N=len(vids[i]))))
            described = self._gen(prompts, self.describe_tokens)
            descs = {}
            for i, r in zip(ok, described):
                d = _first(_json(r), "descriptions")
                descs[i] = [{"description": x} for x in d] if isinstance(d, list) and d else None
                logs[i]["describe"] = r
            have = [i for i in ok if descs[i]]
            replies = self._gen([[{"role": "user", "content": [{"type": "text", "text": _fill(
                DNA_PROGRESS, task=tasks[i], description=json.dumps(descs[i]), N=len(descs[i]))}]}] for i in have],
                self.progress_tokens)
            prog = {i: None for i in ok}
            for i, r in zip(have, replies):
                prog[i] = dna_progress(_json(r), len(descs[i]))
                logs[i]["progress"] = r
        for i in ok:
            self.last_replies[id(trajs[i])] = logs[i]
        return [prog[i][-1] if i in prog and prog[i] else None for i in range(len(trajs))]

    def compare(self, pairs):
        uniq = list({id(t): t for p in pairs for t in p}.values())
        s = dict(zip(map(id, uniq), self.scores(uniq)))
        out = []
        for a, b in pairs:
            sa, sb = s[id(a)], s[id(b)]
            if sa is None or sb is None or abs(sa - sb) <= self.margin:
                out.append(0.5)
            else:
                out.append(1.0 if sa > sb else 0.0)
        return np.array(out)
