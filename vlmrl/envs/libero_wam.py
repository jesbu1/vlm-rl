"""VLM-RL on LIBERO with imagined moves, evaluated in the real simulator (``vlmrl.envs.libero`` through
``vlmrl.flexpi.server``; give the eval sets ``role: eval``, for which these factories return the simulator bundle).

``env=libero_wam`` (``make_libero_wam``): our world-action model (``vlmrl/wam``, trained on LIBERO episodes collected
with the straight-line controller, ``scripts/libero_wam_collect.py``) behind ``WorldModelVecEnv``
(``wam="vlmrl.wam.adapter:make_wam"``). Episodes start from recorded observations (``dataset_loader``, by default
``vlmrl.wam.data:offline_records`` over the training tasks' shards); ``max_turns=1`` is one-step offline RL. The VLM
sees what it sees in the simulator: the image, the gripper, and the BDDL goal's object and its target relative to the
hand (named from ``task_meta``, ``libero_wam_collect.py --meta``), here the WAM's predicted object offset and the
dead-reckoned target offset; ``reward=pref_wam_value_reach`` ranks moves by the success and value heads, then by them.

``env=libero_flexpi_wam`` (``make_libero_flexpi_wam``): the earlier one-step attempt through Flex-π fine-tuned as a world
model (``vlmrl.flexpi.wam``, over HTTP; no-go, ``docs/environments/libero.md``). A training episode is one turn from a
recorded demonstration state (``scripts/flexpi_starts.py``); the reward scores that one imagined outcome
(``vlmrl.flexpi.wam.SCORES``, or ``action_align`` against the waypoint expert's move, ``ref_action``).
"""
from __future__ import annotations

import json
import os

import numpy as np

from vlmrl.envs.base import EnvBundle
from vlmrl.envs.libero import LiberoConfig, LiberoTextInterface, make_libero, parse_tasks
from vlmrl.types import Obs


class StartRecords:
    """Start states from ``scripts/flexpi_starts.py``'s ``index.json``: the given tasks' states of demonstrations
    ``demos`` (``"lo-hi"``), uniformly."""

    def __init__(self, starts_dir: str, tasks, demos: str = "0-44"):
        lo, _, hi = str(demos).partition("-")
        keep = range(int(lo), int(hi or lo) + 1)
        index = json.load(open(os.path.join(starts_dir, "index.json")))["tasks"]
        self.items, self.env_names, self.weights = [], [f"{s}:{t}" for s, t in tasks], None
        for name in self.env_names:
            recs = [r for r in index[name] if r["demo"] in keep]
            assert recs, f"no start states of {name} in {starts_dir}"
            self.items += recs

    def sample(self, n, rng):
        out = []
        for i in rng.integers(len(self.items), size=n):
            r = self.items[int(i)]
            suite, tid = r["task"].split(":")
            out.append({**r, "suite": suite, "task_id": int(tid), "env_name": r["task"]})
        return out


def make_libero_flexpi_wam(wam_url: str = "http://localhost:8780", starts_dir: str = "", demos: str = "0-44",
                           wam_max_turns: int = 1, role: str = "train", **libero_kwargs) -> EnvBundle:
    """``env=libero_flexpi_wam``. ``wam_max_turns``: imagined moves per training episode (> 1 with a
    command-conditioned server, ``vlmrl.flexpi.wam --cond``, which keeps the object lines and ``goal_progress``
    dead-reckoned). Every other keyword is a ``vlmrl.envs.libero.LiberoConfig`` field (the interface, and the simulator
    for evaluation)."""
    if role == "eval":
        return make_libero(**libero_kwargs)
    from vlmrl.envs.remote import RemoteWAM
    from vlmrl.envs.world_model import WorldModelVecEnv
    from vlmrl.flexpi.wam import SCORES
    sim = make_libero(**libero_kwargs)
    starts = StartRecords(starts_dir, parse_tasks(libero_kwargs.get("train_tasks", ["libero_spatial:0-6"])), demos)
    return EnvBundle(make_vec_env=lambda: WorldModelVecEnv(RemoteWAM(wam_url), carry_keys=("env_name", "objects"),
                                                           extra_keys=("moved", "objects", "goal_progress", *SCORES)),
                     interface=sim.interface, train_sampler=starts, eval_sampler=sim.eval_sampler,
                     max_turns=wam_max_turns)


class RecordStarts:
    """Offline start states: random records (``image``, ``state``, ``object_offset``, ``goal_offset``, ``env_name``,
    ``instruction``, optionally ``ref_action``) of the given tasks, with the goal object's and target's names."""

    def __init__(self, records, tasks, meta: dict):
        want = {f"{s}:{t}" for s, t in tasks}
        self.records = [r for r in records if str(r["env_name"]) in want]
        assert self.records, f"no offline records of {sorted(want)}"
        self.meta, self.env_names, self.weights = meta, sorted(want), None

    def sample(self, n, rng):
        out = []
        for i in rng.integers(len(self.records), size=n):
            r = dict(self.records[int(i)])
            m = self.meta.get(str(r["env_name"]), {})
            suite, tid = str(r["env_name"]).split(":")
            r.update(suite=suite, task_id=int(tid), object=m.get("object"), target=m.get("target"),
                     instruction=r.get("instruction") or m.get("instruction", ""))
            out.append(r)
        return out


def libero_obs(frame, ex: dict, start: dict) -> Obs:
    """``WorldModelVecEnv(obs_fn=...)``: an ``Obs`` shaped like the simulator's (``vlmrl.envs.libero``): state = hand
    xyz cm + gripper opening; ``objects`` = the goal object and its target relative to the hand, from the WAM's
    (predicted / dead-reckoned) offsets, or the start state's at reset."""
    src = {**start, **ex}
    objs = []
    for name, key in ((start.get("object"), "object_offset"), (start.get("target"), "goal_offset")):
        v = src.get(key)
        if name and v is not None and np.isfinite(np.asarray(v, float)).all():
            objs.append({"name": name, "offset": np.asarray(v, np.float32)})
    g = src.get("goal_offset")
    extras = {"env_name": start.get("env_name"), "objects": objs, "moved": ex.get("moved"),
              "object_offset": src.get("object_offset"),
              "goal_offset": None if g is None or not np.isfinite(np.asarray(g, float)).all() else g,
              "success_prob": float(ex.get("success_prob", 0.0))}
    if "ref_action" in src and src["ref_action"] is not None:
        extras["ref_action"] = src["ref_action"]
    return Obs(image=frame, state=np.asarray(src["state"], np.float32), extras=extras)


def make_libero_wam(wam: str = "vlmrl.wam.adapter:make_wam", wam_kwargs: dict | None = None,
                    dataset_loader: str = "vlmrl.wam.data:offline_records", dataset_kwargs: dict | None = None,
                    task_meta: str = "", wam_max_turns: int = 1, role: str = "train", **libero_kwargs) -> EnvBundle:
    """``env=libero_wam``. ``wam_max_turns``: imagined moves per training episode (1: one-step). Every other keyword is
    a ``LiberoConfig`` field (the interface, and the simulator for evaluation)."""
    if role == "eval":
        return make_libero(**libero_kwargs)
    import importlib
    import inspect

    from vlmrl.envs.world_model import WorldModelVecEnv
    cfg = LiberoConfig(**libero_kwargs)
    mod, fn = dataset_loader.split(":")
    records = getattr(importlib.import_module(mod), fn)(**(dataset_kwargs or {}))
    meta = json.load(open(task_meta)) if task_meta else {}
    starts = RecordStarts(records, parse_tasks(cfg.train_tasks), meta)
    mod, fn = wam.split(":")
    factory = getattr(importlib.import_module(mod), fn)
    kw = dict(wam_kwargs or {})
    model = factory(cfg=cfg, **kw) if "cfg" in inspect.signature(factory).parameters else factory(**kw)
    return EnvBundle(make_vec_env=lambda: WorldModelVecEnv(model, carry_keys=("env_name",), obs_fn=libero_obs),
                     interface=LiberoTextInterface(cfg.max_delta, cfg.include_state, cfg.object_text, cfg.reason,
                                                   cfg.scene_notes),
                     train_sampler=starts, eval_sampler=starts, max_turns=wam_max_turns)
