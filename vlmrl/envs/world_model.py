"""Adapter: any learned world(-action) model -> ``VecEnv``.

A WAM only has to implement two batched calls:

    init(start_states)          -> model states  (encode offline reference frames / latents)
    step(states, actions)       -> next states, frames, extras

``WorldModelVecEnv`` handles slot bookkeeping, so the trainer cannot tell a WAM from the simulator.
Rewards normally come from a ``PreferenceModel`` (see ``vlmrl.rewards.preference_reward``) that
compares imagined trajectories within a GRPO group -- the env itself can return reward 0.
"""
from __future__ import annotations

from typing import Any, Callable, Protocol, Sequence

import numpy as np

from vlmrl.types import Obs, StepResult


class WorldActionModel(Protocol):
    def init(self, start_states: Sequence[dict[str, Any]]) -> list[Any]: ...

    def step(self, states: list[Any], actions: np.ndarray) -> tuple[list[Any], list[np.ndarray], dict[str, np.ndarray]]:
        """Batched transition. ``extras`` may contain per-item arrays such as ``reward``, ``done``
        (probability or bool), ``success`` or ``state`` (a low-dim estimate for the prompt)."""
        ...

    def render(self, states: list[Any]) -> list[np.ndarray]: ...


class WorldModelVecEnv:
    def __init__(self, wam: WorldActionModel, carry_keys: Sequence[str] = ("goal",),
                 done_threshold: float = 0.5, obs_fn: Callable[..., Obs] | None = None,
                 extra_keys: Sequence[str] = ()):
        """``carry_keys``: start-state fields copied into every ``Obs.extras`` (e.g. the goal, which a
        text interface may verbalise). ``extra_keys``: fields of the WAM's per-step ``extras`` (and of the start state,
        for the first observation) copied into ``Obs.extras``, e.g. Metaworld's ``object_offset`` / ``moved``.
        ``obs_fn(frame, extras_i, start_state)`` overrides Obs building. A WAM with a batched ``predict_action(states)``
        (its action head) also puts ``ref_action`` in every observation, the reference an action-alignment reward
        compares the policy's move with; at reset a start state's own ``ref_action`` (the recorded or scripted expert's
        move there) takes precedence."""
        self.wam, self.carry_keys, self.done_threshold = wam, tuple(carry_keys), done_threshold
        self.obs_fn = obs_fn
        self.extra_keys = tuple(extra_keys)
        self._states: list[Any] = []
        self._starts: list[dict] = []

    def _obs(self, k, frame, ex):
        if self.obs_fn:
            return self.obs_fn(frame, ex, self._starts[k])
        extras = {c: self._starts[k][c] for c in self.carry_keys if c in self._starts[k]}
        extras.update({c: ex[c] for c in self.extra_keys if c in ex})
        if "ref_action" in ex:
            extras["ref_action"] = ex["ref_action"]
        state = ex.get("state")
        return Obs(image=frame, state=None if state is None else np.asarray(state), extras=extras)

    def reset(self, start_states):
        self._starts = list(start_states)
        self._states = self.wam.init(self._starts)
        frames = self.wam.render(self._states)
        refs = self._ref_actions(self._states)
        out = []
        for k, f in enumerate(frames):
            ex = {c: self._starts[k][c] for c in (*self.extra_keys, "state") if c in self._starts[k]}
            if self._starts[k].get("ref_action") is not None:      # a recorded / expert action at the start state wins
                ex["ref_action"] = np.asarray(self._starts[k]["ref_action"])
            elif refs is not None:
                ex["ref_action"] = refs[k]
            out.append(self._obs(k, f, ex))
        return out

    def _ref_actions(self, states):
        pa = getattr(self.wam, "predict_action", None)
        return None if pa is None or not states else np.asarray(pa(states))

    def step(self, ids, actions):
        ids = list(ids)
        nxt, frames, extras = self.wam.step([self._states[k] for k in ids], np.stack(actions))
        refs = self._ref_actions(nxt)
        if refs is not None:
            extras = {**extras, "ref_action": refs}
        out = []
        for j, k in enumerate(ids):
            self._states[k] = nxt[j]
            ex = {key: v[j] for key, v in extras.items()}
            done = bool(float(ex.get("done", 0.0)) >= self.done_threshold)
            info = {key: v for key, v in ex.items() if key != "state"}
            info["success"] = bool(ex.get("success", False))
            out.append(StepResult(obs=self._obs(k, frames[j], ex), reward=float(ex.get("reward", 0.0)),
                                  terminated=done, info=info))
        return out

    def close(self):
        pass
