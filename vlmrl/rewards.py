"""Group-level reward functions.

GRPO compares the G rollouts that share a start state. A reward function therefore sees whole
*groups* and returns one scalar score per trajectory. That makes scalar rewards (success, return,
shaped distance) and *relative* signals (pairwise preferences from a WAM / VLM judge / human) the
same kind of object: ``groups -> scores``.

    RewardFn = Callable[[list[list[Trajectory]]], list[list[float]]]
"""
from __future__ import annotations

import itertools
import re
from typing import Callable, Protocol, Sequence

import numpy as np

from vlmrl.types import Trajectory

Groups = list[list[Trajectory]]
RewardFn = Callable[[Groups], list[list[float]]]


# ----------------------------------------------------------------------------- scalar rewards

def per_traj(fn: Callable[[Trajectory], float]) -> RewardFn:
    """Lift a per-trajectory scalar into a group reward."""
    return lambda groups: [[float(fn(t)) for t in g] for g in groups]


def success_reward() -> RewardFn:
    """PEAR's signal: 1 if the task succeeded, else 0."""
    return per_traj(lambda t: float(t.success))


def return_reward() -> RewardFn:
    return per_traj(lambda t: t.env_return)


def info_reward(key: str, reduce: str = "last", scale: float = 1.0) -> RewardFn:
    """Read a per-step ``info[key]`` (e.g. ``dist`` for PointMaze -> use scale=-1). Turns without the key are skipped
    (an invalid first reply ends the episode before the env reported anything: ``rollout`` carries only the obs
    extras then), and an episode with none scores 0."""
    red = {"last": lambda xs: xs[-1], "sum": sum, "mean": np.mean, "min": min, "max": max}[reduce]

    def one(t) -> float:
        xs = [s.result.info[key] for s in t.turns if key in s.result.info]
        return scale * float(red(xs)) if xs else 0.0
    return per_traj(one)


def format_penalty(coef: float = 1.0) -> RewardFn:
    """-coef * fraction of turns whose output failed to parse."""
    return per_traj(lambda t: -coef * t.num_invalid / max(1, len(t.turns)))


def efficiency_bonus(coef: float = 0.1, max_turns: int = 1) -> RewardFn:
    """Small bonus for finishing in fewer turns (only applied to successful episodes)."""
    return per_traj(lambda t: coef * (1 - len(t.turns) / max_turns) if t.success else 0.0)


def combine(*terms: tuple[RewardFn, float]) -> RewardFn:
    def fn(groups):
        total = [[0.0] * len(g) for g in groups]
        for rf, w in terms:
            for gi, row in enumerate(rf(groups)):
                for i, v in enumerate(row):
                    total[gi][i] += w * v
        return total
    fn.parts = [rf for rf, _ in terms]
    return fn


# ----------------------------------------------------------------------------- the rationale's faithfulness

# a rationale that says the gripper holds something (LIBERO mid-training's rationales, vlmrl.midtrain.reasoning)
CLAIMS_HOLD = re.compile(r"\b(closed on the|held between|holding the|still holding)\b", re.IGNORECASE)


def hold_claim(turn, reason: str | None, min_chars: int = 10) -> tuple[bool, bool] | None:
    """One turn's hold check, for replies that reason before the move (``reason=motion``; ``when_needed``'s replies
    with at least ``min_chars`` before the move) on observations with scene facts: ``(held, claims a hold)``, the
    simulator's fact and the rationale's claim. None when nothing is checked (an interface that does not reason, no
    facts, no reply, a bare move). ``vlmrl.trainer.rationale_faithfulness`` counts these; ``FaithfulnessPenalty``
    charges the contradictions."""
    if reason not in ("motion", "when_needed"):
        return None
    facts = ((turn.obs.extras or {}).get("facts") if turn.obs is not None else None) or None
    if facts is None or not turn.response:
        return None
    if reason == "when_needed" and len(turn.response[:max(0, turn.response.rfind("{"))].strip()) < min_chars:
        return None                                       # a bare move: nothing claimed
    return facts.get("held") is not None, bool(CLAIMS_HOLD.search(turn.response))


def contradicting_turns(t: Trajectory, reason: str | None, min_chars: int = 10) -> int:
    """The turns whose rationale contradicts the simulator: a hold claimed with nothing held, or denied while held."""
    return sum(1 for turn in t.turns if (c := hold_claim(turn, reason, min_chars)) is not None and c[0] != c[1])


class FaithfulnessPenalty:
    """``-per_turn`` for every turn whose rationale contradicts the simulator's facts (it claims a hold while the
    gripper is empty, or denies one while holding; ``hold_claim``), at most ``-cap`` per episode (the default, -0.25,
    equals LIBERO's whole goal-progress term). Success alone lets RL grow wrong but harmless claims. The check needs
    the interface's reasoning mode: the trainer binds it (``bind_reward(fn, interface=...)``)."""

    def __init__(self, per_turn: float = 0.05, cap: float = 0.25, min_chars: int = 10):
        self.per_turn, self.cap, self.min_chars = per_turn, cap, min_chars
        self.reason, self.bound = None, False

    def bind(self, interface=None, **_):
        if interface is not None:
            self.reason, self.bound = getattr(interface, "reason", None), True

    def __call__(self, groups):
        if not self.bound:
            raise RuntimeError("FaithfulnessPenalty is not bound to an interface (bind_reward(fn, interface=...))")
        return [[-min(self.cap, self.per_turn * contradicting_turns(t, self.reason, self.min_chars)) for t in g]
                for g in groups]


# ----------------------------------------------------------------------------- preferences

class PreferenceModel(Protocol):
    """P(a preferred over b). Batched so a WAM / judge can score all pairs in one pass."""

    def compare(self, pairs: Sequence[tuple[Trajectory, Trajectory]]) -> np.ndarray: ...


def bradley_terry(n: int, pairs: list[tuple[int, int]], probs: np.ndarray, iters: int = 50,
                  eps: float = 1e-3) -> np.ndarray:
    """Fit BT strengths from soft pairwise outcomes with the MM algorithm; return log-strengths."""
    W = np.full((n, n), eps)  # W[i, j] = (soft) wins of i over j
    for (i, j), p in zip(pairs, probs):
        W[i, j] += p
        W[j, i] += 1 - p
    np.fill_diagonal(W, 0)
    N = W + W.T
    s = np.ones(n)
    for _ in range(iters):
        denom = (N / (s[:, None] + s[None, :])).sum(1)
        s = W.sum(1) / np.maximum(denom, 1e-12)
        s /= np.exp(np.log(s).mean())
    return np.log(s)


def preference_reward(model: PreferenceModel, mode: str = "winrate", max_pairs: int | None = None,
                      seed: int = 0) -> RewardFn:
    """Turn within-group pairwise preferences into per-trajectory scores.

    * ``winrate``: mean P(i beats j) over the other members (Borda/Copeland-style), in [0, 1].
    * ``bt``: Bradley-Terry log-strengths (only differences matter; advantage centering removes the offset).

    ``max_pairs`` subsamples pairs per group (G=8 -> 28 pairs; cheap for a WAM, maybe not for a big judge).
    Both orders (a,b) and (b,a) are queried and averaged to cancel position bias.
    """
    rng = np.random.default_rng(seed)

    def fn(groups):
        jobs = []  # (group, i, j)
        for gi, g in enumerate(groups):
            pairs = list(itertools.combinations(range(len(g)), 2))
            if max_pairs and len(pairs) > max_pairs:
                pairs = [pairs[k] for k in rng.choice(len(pairs), max_pairs, replace=False)]
            jobs += [(gi, i, j) for i, j in pairs]
        fwd = model.compare([(groups[g][i], groups[g][j]) for g, i, j in jobs])
        bwd = model.compare([(groups[g][j], groups[g][i]) for g, i, j in jobs])
        p = 0.5 * (np.asarray(fwd) + 1 - np.asarray(bwd))
        out = []
        for gi, g in enumerate(groups):
            idx = [k for k, (gg, _, _) in enumerate(jobs) if gg == gi]
            prs = [(jobs[k][1], jobs[k][2]) for k in idx]
            pk = p[idx]
            if mode == "bt":
                out.append(bradley_terry(len(g), prs, pk).tolist())
            else:
                wins, cnt = np.zeros(len(g)), np.zeros(len(g))
                for (i, j), q in zip(prs, pk):
                    wins[i] += q; wins[j] += 1 - q; cnt[i] += 1; cnt[j] += 1
                out.append((wins / np.maximum(cnt, 1)).tolist())
        return out

    fn.model = model           # bind_reward reaches a judge through this (it needs the trainer's generator)
    return fn


class ScoreFnPreference:
    """Preference model induced by a scalar score with a logistic link (temperature ``tau``).

    Useful as (a) a test oracle for the preference pipeline, and (b) a template for a WAM preference
    head: replace ``score`` with the WAM's progress/value estimate on imagined trajectories.
    """

    def __init__(self, score: Callable[[Trajectory], float], tau: float = 0.1, margin: float = 0.0):
        self.score, self.tau, self.margin = score, tau, margin

    def compare(self, pairs):
        """``margin``: score differences below it are ties (p = 0.5), so a group of practically equal outcomes has no
        spread and is filtered, instead of z-scoring tiny differences into full-size advantages."""
        d = np.array([self.score(a) - self.score(b) for a, b in pairs])
        d = np.where(np.abs(d) < self.margin, 0.0, d)
        return 1 / (1 + np.exp(-d / self.tau))


def _final_extra(t: Trajectory, key: str, default: float = 0.0) -> float:
    """A scalar the env reports in every observation (``Obs.extras``), read at the episode's final state."""
    return float(t.turns[-1].result.obs.extras.get(key, default)) if t.turns else default


def mw_final_score(t: Trajectory) -> float:
    """Metaworld ground truth: success first, then the dense reward at the final state (0-10), on a log scale.

    Far from the object Metaworld's reward is small but still ordered (push: 0.026 at 26 cm from the puck, 0.072 at
    13 cm, 2.0 at 6 cm). The log makes differences relative, so a tie margin means "within x%" at every distance; an
    absolute margin turned every early push comparison into a tie. log(1e-3 + r) spans < 10, so +10 for success
    always wins.

    An episode that ended on an invalid reply ranks below every valid one (ties among themselves). Scored by its
    final state, it would often *beat* the valid episodes: early on, moving the hand usually lowers Metaworld's reward,
    so stopping at the start wins, and the policy learned to answer invalidly (Qwen3.5: 14% -> 99% invalid in 3
    updates)."""
    if t.end_reason == "invalid":
        return -20.0
    return 10.0 * t.success + float(np.log(1e-3 + _final_extra(t, "mw_progress")))


class LexPreference:
    """Lexicographic preference: the first key whose values differ by at least its margin decides (1 or 0); within
    every margin is a tie (0.5). Use it when one criterion must dominate the next whatever their scales."""

    def __init__(self, keys: Sequence[tuple[Callable[[Trajectory], float], float]]):
        self.keys = list(keys)

    def compare(self, pairs):
        out = []
        for a, b in pairs:
            p = 0.5
            for key, margin in self.keys:
                d = key(a) - key(b)
                if abs(d) >= margin:
                    p = 1.0 if d > 0 else 0.0
                    break
            out.append(p)
        return np.array(out)


def mw_object_first() -> LexPreference:
    """Metaworld ground truth, object progress before the dense reward. Rollout a beats b if, in order:
    1. a ended on a valid reply and b on an invalid one;
    2. a succeeded and b did not;
    3. a's task object ended at least 1 cm closer to the goal (``info["obj_to_target"]``; reach: the hand);
    4. a's final dense reward is higher (log scale, within 2% is a tie), as in ``pref_mw``.

    Why step 3: on push, Metaworld's dense reward at the final state is highest for *holding* the puck where it is
    (about 1 + 2 * 2 + 5 * 0.1 = 5.5 with the hand on it), while pushing it partway and losing contact scores
    2 * grasp < 2. Ranking by that alone taught the cloned policy to grip the puck and hold still (success 0.12 -> 0.01
    in 15 updates). Group members share the start, so a smaller final distance is more progress."""
    return LexPreference([
        (lambda t: float(t.end_reason != "invalid"), 0.5),
        (lambda t: float(t.success), 0.5),
        (lambda t: -100.0 * _final_extra(t, "mw_obj_dist"), 1.0),
        (lambda t: float(np.log(1e-3 + _final_extra(t, "mw_progress"))), 0.02),
    ])


def _obj_to_goal(t: Trajectory) -> float | None:
    """Distance (cm) between the task object and the goal at the final state, from the observation's
    ``object_offset`` / ``goal_offset`` (both relative to the hand); None when either is unknown."""
    if not t.turns or t.turns[-1].result is None:
        return None
    ex = t.turns[-1].result.obs.extras or {}
    o, g = ex.get("object_offset"), ex.get("goal_offset")
    if o is None or g is None:
        return None
    d = np.asarray(g, dtype=float)[:3] - np.asarray(o, dtype=float)[:3]
    return float(np.linalg.norm(d)) if np.isfinite(d).all() else None


def _hand_to_obj(t: Trajectory) -> float:
    """Minus the hand's distance (cm) to the task object at the final state (``object_offset``); NaN if unknown."""
    ex = (t.turns[-1].result.obs.extras or {}) if t.turns and t.turns[-1].result is not None else {}
    o = ex.get("object_offset")
    o = np.asarray(o, dtype=float)[:3] if o is not None else np.full(3, np.nan)
    return -float(np.linalg.norm(o)) if np.isfinite(o).all() else float("nan")


def wam_object_first(reach: bool = False) -> LexPreference:
    """``mw_object_first`` for rollouts imagined by a Metaworld WAM, from its own predictions (no simulator): a beats b
    if, in order, a ended on a valid reply and b did not; a succeeded (the WAM's success head) and b did not; a's task
    object ended at least 1 cm closer to the goal (the WAM's predicted object offset against the goal offset, which it
    dead-reckons from the start state's); (``reach``) a's hand ended at least 1 cm closer to the object (one move
    rarely moves the object; LIBERO probe: docs/environments/libero.md); a's highest success probability is at least
    0.05 higher. A rollout without an object / goal estimate ties on that key."""
    def obj(t):
        d = _obj_to_goal(t)
        return float("nan") if d is None else -d          # cm; NaN never clears the margin: a tie on this key

    def p_success(t):
        ps = [float((tn.result.info or {}).get("success_prob", 0.0)) for tn in t.turns if tn.result is not None]
        return max(ps, default=0.0)
    return LexPreference([
        (lambda t: float(t.end_reason != "invalid"), 0.5),
        (lambda t: float(t.success), 0.5),
        (obj, 1.0),
        *([(_hand_to_obj, 1.0)] if reach else []),
        (p_success, 0.05),
    ])


def wam_value_first(margin: float = 0.005, object_tiebreak: bool = True, reach: bool = False) -> LexPreference:
    """For rollouts imagined by a WAM with a value head (``model.value_head``): a beats b if, in order, a ended on a
    valid reply and b did not; a succeeded (the success head) and b did not; the predicted value of a's final imagined
    state (discounted moves to success, in [0, 1]) is at least ``margin`` higher; (``object_tiebreak``) a's object
    ended at least 1 cm closer to the goal; (``reach``) a's hand ended at least 1 cm closer to the object. Unlike the object-to-goal distance, the value credits moves that only
    prepare progress (approaching, grasping), so it fits one-move episodes (probe: the expert's move beats a random one
    0.71 at margin 0.02, 94% of the untied pairs; the object distance alone 0.55)."""
    def value(t):
        info = (t.turns[-1].result.info or {}) if t.turns and t.turns[-1].result is not None else {}
        return float(info["value"]) if "value" in info else float("nan")

    def obj(t):
        d = _obj_to_goal(t)
        return float("nan") if d is None else -d
    keys = [(lambda t: float(t.end_reason != "invalid"), 0.5), (lambda t: float(t.success), 0.5), (value, margin)]
    return LexPreference(keys + ([(obj, 1.0)] if object_tiebreak else []) + ([(_hand_to_obj, 1.0)] if reach else []))


# ----------------------------------------------------------------------------- action alignment and VLM judges

def action_alignment(sigma_cm: float = 2.0, grip_weight: float = 0.25, max_delta: float = 10.0,
                     key: str = "ref_action") -> RewardFn:
    """Per-trajectory score: how closely the policy's moves follow a reference action at each state, mean over turns.

    The reference is ``turn.obs.extras[key]``, in the policy's own action space (Metaworld: dx, dy, dz in cm, then the
    grip sign): the scripted expert at simulator states (``MetaWorldVecEnv(ref_actions=True)``), a WAM's action head at
    imagined states (``WorldModelVecEnv`` with a ``predict_action`` WAM), or the recorded action at dataset states.
    Each turn scores ``(1 - grip_weight) * exp(-d^2 / (2 sigma^2)) + grip_weight * [same grip]``, d the distance between
    the two moves after both are shortened to ``max_delta`` (what the controller executes); an invalid reply scores 0.
    Turns without a reference are skipped."""
    def clip(v):
        v = np.asarray(v, dtype=float)[:3]
        n = np.linalg.norm(v)
        return v * (max_delta / n) if n > max_delta else v

    def score(t):
        vals = []
        for turn in t.turns:
            ref = (turn.obs.extras or {}).get(key) if turn.obs is not None else None
            if ref is None:
                continue
            if turn.action is None:
                vals.append(0.0)
                continue
            a, r = np.asarray(turn.action, dtype=float), np.asarray(ref, dtype=float)
            d = float(np.linalg.norm(clip(a) - clip(r)))
            same_grip = float(np.sign(a[3]) == np.sign(r[3])) if len(a) > 3 and len(r) > 3 else 1.0
            vals.append((1 - grip_weight) * float(np.exp(-0.5 * (d / sigma_cm) ** 2)) + grip_weight * same_grip)
        return float(np.mean(vals)) if vals else 0.0
    return per_traj(score)


class VLMJudgePreference:
    """P(trajectory a ends closer to completing its task than b), judged by a VLM from the two final frames.

    For rollouts imagined by a world model (no ground-truth progress), or any env. ``generate(convs, max_new_tokens,
    temperature)`` is a batched chat call; ``bind_reward`` sets it from the trainer's rollout server (``use="policy"``:
    the model being trained; ``"base"``: its base model, adapters off, which the policy cannot drift). The judge answers
    A or B (greedy); ``preference_reward`` asks both orders and averages, which cancels position bias. A reply that
    names neither counts as a tie."""

    PROMPT = ("Two attempts at the same robot task, each shown by its last camera frame. Task: {task} Which attempt is "
              "closer to having completed the task? Answer with only the letter A or B.")

    def __init__(self, use: str = "base", max_new_tokens: int = 16, thinking: bool = False, frames: str = "last"):
        assert use in ("base", "policy"), use
        self.use, self.max_new_tokens, self.thinking, self.frames = use, max_new_tokens, thinking, frames
        self.generate = None

    def bind(self, generator=None, **_):
        if generator is None or self.generate is not None:
            return
        g = generator
        if self.use == "base" and hasattr(generator, "base_model"):
            import copy
            g = copy.copy(generator)
            g.current = generator.base_model          # the request names the base model: no LoRA adapter
        self.generate = lambda convs: g.generate(convs, self.max_new_tokens, 0.0)

    @staticmethod
    def _final_frame(t):
        for turn in reversed(t.turns):
            img = getattr(turn.result.obs, "image", None) if turn.result is not None else None
            if img is not None:
                return img
        return None

    @staticmethod
    def _task(t):
        s = t.start_state if isinstance(t.start_state, dict) else {}
        if s.get("instruction"):
            return str(s["instruction"])
        if s.get("env_name"):
            from vlmrl.envs.metaworld import task_text
            return task_text(str(s["env_name"]))
        return "the task in the instruction"

    def compare(self, pairs):
        from PIL import Image
        if self.generate is None:
            raise RuntimeError("VLMJudgePreference is not bound to a generator (bind_reward(reward_fn, generator=...))")
        jobs, out = [], np.full(len(pairs), 0.5)
        for k, (a, b) in enumerate(pairs):
            fa, fb = self._final_frame(a), self._final_frame(b)
            if fa is None or fb is None:
                continue
            content = [{"type": "text", "text": "Attempt A:"}, {"type": "image", "image": Image.fromarray(np.asarray(fa))},
                       {"type": "text", "text": "Attempt B:"}, {"type": "image", "image": Image.fromarray(np.asarray(fb))},
                       {"type": "text", "text": self.PROMPT.format(task=self._task(a))}]
            jobs.append((k, [{"role": "user", "content": content}]))
        if not jobs:
            return out
        texts = self.generate([c for _, c in jobs])
        for (k, _), txt in zip(jobs, texts):
            txt = txt.rsplit("</think>", 1)[-1] if "</think>" in (txt or "") else (txt or "")
            m = re.search(r"\b([AB])\b", txt.strip().upper())
            out[k] = 1.0 if m and m.group(1) == "A" else 0.0 if m else 0.5
        return out


def _judges():
    import vlmrl.judges
    return vlmrl.judges


def bind_reward(fn, **ctx) -> None:
    """Hand runtime objects (``generator=`` the trainer's rollout server, ``interface=`` its env's interface) to every
    reward part that needs them (a VLM judge, ``FaithfulnessPenalty``), through ``combine`` and
    ``preference_reward``."""
    if hasattr(fn, "bind"):
        fn.bind(**ctx)
    model = getattr(fn, "model", None)
    if model is not None and hasattr(model, "bind"):
        model.bind(**ctx)
    for part in getattr(fn, "parts", []) or []:
        bind_reward(part, **ctx)


# ----------------------------------------------------------------------------- registry

def build_reward(spec: str, max_turns: int = 1) -> RewardFn:
    """Build from a compact spec: ``"success"``, ``"success+0.1*format"``, ``"pref_oracle_dist"``,
    or ``"module.path:factory"`` (a zero-arg callable returning a RewardFn)."""
    if ":" in spec:
        import importlib
        mod, fn = spec.split(":")
        return getattr(importlib.import_module(mod), fn)()
    named = {
        "success": success_reward,
        "return": return_reward,
        "format": lambda: format_penalty(1.0),
        "neg_dist": lambda: info_reward("dist", "last", -1.0),
        # PointMaze: final shortest-path distance in cells (walls respected), so moving toward the goal through a
        # wall or into a dead end is not rewarded the way Euclidean distance rewards it
        "neg_geo_dist": lambda: info_reward("geo_dist", "last", -1.0),
        # LIBERO (vlmrl.envs.libero): how much of the BDDL goal objects' initial distance to their targets is closed
        "goal_progress": lambda: info_reward("goal_progress", "last", 1.0),
        # LIBERO, one imagined move (vlmrl.flexpi.wam.SCORES): the outcome against the demonstration's state where the
        # waypoint expert's move ends (DINO pooled / per patch, minus the depth error), its final frame (goal_sim), a
        # learned value of the outcome (value)
        **{k: (lambda k=k: info_reward(k, "last", 1.0))
           for k in ("demo_sim", "demo_patch", "goal_sim", "neg_depth_err", "value")},
        "efficiency": lambda: efficiency_bonus(1.0, max_turns),
        # LIBERO with reasoning and scene facts: -0.05 per turn whose rationale contradicts whether the gripper holds
        # anything, at most -0.25 per episode (FaithfulnessPenalty; e.g. success+0.25*goal_progress+faithfulness_penalty)
        "faithfulness_penalty": lambda: FaithfulnessPenalty(),
        # preference pipeline driven by a privileged-state oracle: prefers lower final distance, then success
        "pref_oracle_dist": lambda: preference_reward(ScoreFnPreference(
            lambda t: (2.0 * t.success - (t.turns[-1].result.info["dist"] if t.turns else 0.0)), tau=0.2)),
        # Metaworld: preferences from the ground-truth dense reward. Within a group, a success beats a failure, then
        # the higher Metaworld reward (0-10) at the final state wins (ties: within 2%); win rates become the scores, so
        # every group with any progress difference has a signal (sparse success alone gives none on push early on)
        "pref_mw": lambda: preference_reward(ScoreFnPreference(mw_final_score, tau=0.1, margin=0.02)),
        "mw_progress": lambda: per_traj(lambda t: _final_extra(t, "mw_progress")),
        # Metaworld, object first: valid, then success, then the object >= 1 cm closer to the goal, then pref_mw's
        # dense-reward rule (see mw_object_first: on push the dense reward alone favours holding the puck still)
        "pref_mw_obj": lambda: preference_reward(mw_object_first()),
        "mw_obj_dist": lambda: per_traj(lambda t: -_final_extra(t, "mw_obj_dist")),
        # how closely each move follows a reference action at its state (ref_action in the observation extras: the
        # scripted expert in the simulator, a WAM's action head in imagination); see action_alignment
        "action_align": lambda: action_alignment(),
        # Metaworld through a WAM: mw_object_first from the WAM's own predictions (success head, object vs goal)
        "pref_wam_obj": lambda: preference_reward(wam_object_first()),
        # ... then the hand closer to the object (credits approaching it, which one move does without moving it)
        "pref_wam_obj_reach": lambda: preference_reward(wam_object_first(reach=True)),
        # ... or by the WAM's value head (discounted moves to success): credits preparatory moves; for one-move episodes
        "pref_wam_value": lambda: preference_reward(wam_value_first()),
        # ... then the object, then the hand closer to it (LIBERO probe: 0.74 of one-move pairs, the value alone 0.73)
        "pref_wam_value_reach": lambda: preference_reward(wam_value_first(reach=True)),
        # a VLM judges the final frames pairwise (world-model rollouts have no ground-truth progress); the trainer binds
        # it to its rollout server: the base model (adapters off), or the policy itself
        "pref_vlm_judge": lambda: preference_reward(VLMJudgePreference(use="base")),
        "pref_vlm_judge_policy": lambda: preference_reward(VLMJudgePreference(use="policy")),
        # published VLM-judge formats (vlmrl.judges): RL-VLM-F's two-stage (analyze, then label) / one-stage comparison
        # of the final frames, and D&A's describe-then-assess progress over the whole episode (dna / decompose / naive)
        "pref_rlvlmf": lambda: preference_reward(_judges().RLVLMFPreference(stages=2)),
        "pref_rlvlmf1": lambda: preference_reward(_judges().RLVLMFPreference(stages=1)),
        "pref_dna": lambda: preference_reward(_judges().DnAProgress(method="dna")),
        "pref_dna_decompose": lambda: preference_reward(_judges().DnAProgress(method="decompose")),
        "pref_dna_naive": lambda: preference_reward(_judges().DnAProgress(method="naive")),
    }
    terms = []
    for part in spec.split("+"):
        w, name = (part.split("*") if "*" in part else (1.0, part))
        terms.append((named[name.strip()](), float(w)))
    return terms[0][0] if len(terms) == 1 and terms[0][1] == 1.0 else combine(*terms)
