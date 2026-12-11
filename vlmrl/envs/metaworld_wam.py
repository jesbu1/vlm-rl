"""Metaworld VLM-RL with rollouts imagined by a world(-action) model (WAM).

The VLM sees the same prompts and acts in the same space as in the simulator (``vlmrl.envs.metaworld``: one 224 crop of
the corner camera, turn-level hand moves in cm), but each move is executed by a WAM instead of MuJoCo:

* **Online** (``start="live"``): each episode starts from a reset of the real simulator (its frame, hand state, object
  and goal offsets), then continues inside the WAM.
* **Offline** (``start="offline"``): episodes start from recorded frames (``dataset_loader`` returns the records).

Rewards for imagined rollouts (``reward=...`` in the training config):

* ``pref_vlm_judge``: a VLM compares the final imagined frames within each GRPO group (``vlmrl.rewards
  .VLMJudgePreference``; the trainer's rollout server, base model or the policy itself).
* ``action_align``: how closely each move follows a reference action at its state (``ref_action``): the WAM's own
  action head at imagined states (a WAM with ``predict_action``), the recorded expert action at dataset states.
* or a combination, e.g. ``pref_vlm_judge+0.5*action_align``.

Evaluation should stay in the real simulator: give the eval sets ``role: eval`` (this factory then returns the plain
simulator bundle), e.g. ``eval_sets: {train_tasks: {eval_split: train, role: eval}, heldout_tasks: {eval_split: test,
role: eval}}``.

``SimWAM`` is the simulator wrapped as a WAM (a perfect world model whose action head is the scripted expert): it runs
the whole pipeline end to end before a learned WAM exists, and is the upper bound a learned WAM is compared with. A
learned WAM plugs in through ``wam="module:factory"`` (called with ``cfg=`` the Metaworld config and ``wam_kwargs``).
"""
from __future__ import annotations

import importlib
import inspect
from typing import Any, Callable, Sequence

import numpy as np

from vlmrl.envs.base import EnvBundle
from vlmrl.envs.metaworld import (MetaWorldConfig, MetaWorldTextInterface, MetaWorldVecEnv, TaskSampler, make_metaworld,
                                  oracle_action, task_text)
from vlmrl.envs.world_model import WorldModelVecEnv

# per-step fields a Metaworld WAM reports and the text interface reads (Obs.extras)
OBS_KEYS = ("env_name", "object_offset", "goal_offset", "moved", "mw_progress", "mw_obj_dist")


def _sim_env(cfg: MetaWorldConfig, ref_actions: bool = False) -> MetaWorldVecEnv:
    return MetaWorldVecEnv(cfg.benchmark, cfg.seed, cfg.image_size, cfg.camera, cfg.max_delta, cfg.max_substeps,
                           render_size=(cfg.render_width, cfg.render_height), crop=cfg.crop, gain=cfg.gain,
                           goal_marker_scale=cfg.goal_marker_scale, action_frame=cfg.action_frame, ref_actions=ref_actions)


def start_state_from_obs(spec: dict, obs) -> dict:
    """A WAM start state from a real observation: the simulator spec (benchmark, split, env_name, task, seed) plus what a
    learned WAM encodes (the frame, hand state, object / goal offsets) and the instruction."""
    ex = obs.extras or {}
    return {**spec, "image": np.asarray(obs.image), "state": np.asarray(obs.state, dtype=float),
            **{k: ex[k] for k in ("object_offset", "goal_offset", "ref_action") if k in ex},
            "instruction": task_text(spec["env_name"])}


class LiveStartSampler:
    """Online start states: draw tasks like the simulator's ``TaskSampler``, reset the real simulator to them and keep
    its first observation (``start_state_from_obs``). The simulator is created on first use."""

    def __init__(self, cfg: MetaWorldConfig, split: str = "train"):
        train = split == "train"
        self.cfg, self.split = cfg, split
        self.tasks = TaskSampler(cfg.benchmark, split, cfg.seed, n_seeds=cfg.train_seeds if train else 1,
                                 tasks=cfg.train_tasks if train else None)
        self._env: MetaWorldVecEnv | None = None

    @property
    def env_names(self):            # task_sampling=adaptive reweights the underlying task sampler
        return self.tasks.env_names

    @property
    def weights(self):
        return self.tasks.weights

    @weights.setter
    def weights(self, w):
        self.tasks.weights = w

    def sample(self, n, rng):
        specs = self.tasks.sample(n, rng)
        if self._env is None:
            self._env = _sim_env(self.cfg, ref_actions=True)
        return [start_state_from_obs(s, o) for s, o in zip(specs, self._env.reset(specs))]


class OfflineStartSampler:
    """Offline start states: random records of a dataset (each a dict with at least ``image``, ``state``,
    ``env_name``; optionally ``object_offset``, ``goal_offset``, ``instruction`` and ``ref_action``, the recorded expert
    action at that state)."""

    def __init__(self, records: Sequence[dict], split: str = "train"):
        self.records = [r for r in records if r.get("split", split) == split] or list(records)
        assert self.records, "empty offline dataset"

    def sample(self, n, rng):
        out = []
        for i in rng.integers(len(self.records), size=n):
            r = dict(self.records[int(i)])
            r.setdefault("instruction", task_text(str(r["env_name"])))
            out.append(r)
        return out


class SimWAM:
    """The Metaworld simulator as a world-action model: ``init`` resets it to each start state's simulator spec,
    ``step`` executes the moves, ``predict_action`` is the scripted expert. Ground truth for the WAM pipeline."""

    def __init__(self, cfg: MetaWorldConfig):
        self.env = _sim_env(cfg)
        self._obs: list = []

    def init(self, start_states):
        self._obs = list(self.env.reset(list(start_states)))
        return list(range(len(start_states)))

    def render(self, states):
        return [self._obs[k].image for k in states]

    def step(self, states, actions):
        res = self.env.step(list(states), list(actions))
        for k, r in zip(states, res):
            self._obs[k] = r.obs
        extras: dict[str, list] = {"state": [r.obs.state for r in res], "success": [bool(r.info.get("success")) for r in res],
                                   "done": [float(r.terminated) for r in res]}
        for key in OBS_KEYS:
            extras[key] = [r.obs.extras.get(key) for r in res]
        return list(states), [r.obs.image for r in res], extras

    def predict_action(self, states):
        return np.stack([oracle_action(self.env, k) for k in states])


def _load(spec: str) -> Callable:
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


def _build_wam(spec: str, cfg: MetaWorldConfig, kwargs: dict) -> Any:
    factory = _load(spec)
    params = inspect.signature(factory).parameters
    return factory(cfg=cfg, **kwargs) if "cfg" in params else factory(**kwargs)


def make_metaworld_wam(wam: str = "vlmrl.envs.metaworld_wam:SimWAM", wam_kwargs: dict | None = None,
                       start: str = "live", dataset_loader: str | None = None, dataset_kwargs: dict | None = None,
                       role: str = "train", **metaworld_kwargs) -> EnvBundle:
    """``role="eval"``: the plain simulator bundle (evaluate in the real environment). ``role="train"``: the WAM bundle.
    Every other keyword is a ``MetaWorldConfig`` field (benchmark, prompt_style, action_frame, object_text, ...)."""
    assert role in ("train", "eval"), role
    assert start in ("live", "offline"), start
    if role == "eval":
        return make_metaworld(**metaworld_kwargs)
    cfg = MetaWorldConfig(**metaworld_kwargs)
    interface = MetaWorldTextInterface(cfg.max_delta, cfg.prompt_style, cfg.include_state, cfg.swap_instructions,
                                       cfg.action_frame, cfg.scene_notes, cfg.object_text, cfg.goal_text)
    if start == "live":
        train_sampler, eval_sampler = LiveStartSampler(cfg, "train"), LiveStartSampler(cfg, cfg.eval_split)
    else:
        assert dataset_loader, "start=offline needs dataset_loader='module:fn' (returns a list of start-state records)"
        records = _load(dataset_loader)(**(dataset_kwargs or {}))
        train_sampler, eval_sampler = OfflineStartSampler(records, "train"), OfflineStartSampler(records, cfg.eval_split)
    return EnvBundle(
        make_vec_env=lambda: WorldModelVecEnv(_build_wam(wam, cfg, dict(wam_kwargs or {})), carry_keys=("env_name",),
                                              extra_keys=OBS_KEYS),
        interface=interface, train_sampler=train_sampler, eval_sampler=eval_sampler, max_turns=cfg.max_turns,
    )
