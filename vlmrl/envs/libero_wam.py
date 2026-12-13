"""One-step offline VLM-RL on LIBERO through Flex-π as an action-conditioned world model (``vlmrl.flexpi.wam``, served
over HTTP), evaluated in the real simulator (``vlmrl.envs.libero`` through ``vlmrl.flexpi.server``).

A training episode is one turn: it starts from a recorded demonstration state of a training task
(``scripts/flexpi_starts.py``; ``demos``: which of each task's demonstrations), the VLM sees what it sees in the
simulator at that state (the agentview image, the gripper, the goal objects relative to the hand) and gives one move,
which Flex-π imagines once; the reward scores that one outcome (``vlmrl.flexpi.wam.SCORES``, or ``action_align``
against the waypoint expert's move, ``ref_action``), ranked within each GRPO group of moves from the same state.
``role="eval"`` returns the simulator bundle (``make_libero``: full episodes, turn by turn), so give the eval sets
``role: eval``.
"""
from __future__ import annotations

import json
import os

from vlmrl.envs.base import EnvBundle
from vlmrl.envs.libero import LiberoTextInterface, make_libero, parse_tasks
from vlmrl.flexpi.wam import SCORES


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


def make_libero_wam(wam_url: str = "http://localhost:8780", starts_dir: str = "", demos: str = "0-44",
                    role: str = "train", **libero_kwargs) -> EnvBundle:
    """``env=libero_wam``. Every other keyword is a ``vlmrl.envs.libero.LiberoConfig`` field (the interface, and the
    simulator for evaluation)."""
    if role == "eval":
        return make_libero(**libero_kwargs)
    from vlmrl.envs.remote import RemoteWAM
    from vlmrl.envs.world_model import WorldModelVecEnv
    sim = make_libero(**libero_kwargs)
    starts = StartRecords(starts_dir, parse_tasks(libero_kwargs.get("train_tasks", ["libero_spatial:0-6"])), demos)
    return EnvBundle(make_vec_env=lambda: WorldModelVecEnv(RemoteWAM(wam_url), carry_keys=("env_name", "objects"),
                                                           extra_keys=("moved", *SCORES)),
                     interface=sim.interface, train_sampler=starts, eval_sampler=sim.eval_sampler, max_turns=1)
