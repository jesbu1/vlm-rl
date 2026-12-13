"""Offline VLM-RL on LIBERO through Flex-π as an action-conditioned world model (``vlmrl.flexpi.wam``, served over
HTTP), evaluated in the real simulator (``vlmrl.envs.libero`` through ``vlmrl.flexpi.server``).

Training episodes start from frames of Flex-π's LIBERO dataset (``dataset_root``, the training tasks' episodes; ``t``
drawn from their first ``start_frac``), and every move is imagined. The VLM's interface is ``vlmrl.envs.libero``'s
without the goal objects' positions (imagination does not track objects). ``role="eval"`` returns the simulator
bundle (``make_libero``), so give the eval sets ``role: eval``.
"""
from __future__ import annotations

import numpy as np

from vlmrl.envs.base import EnvBundle
from vlmrl.envs.libero import LiberoTextInterface, make_libero, parse_tasks


class DatasetStarts:
    """Start states from dataset episodes of the given tasks (``{"suite", "episode", "t", ...}``). A task's episodes
    are found by its instruction (``instructions["suite:id"]``, the benchmark's): the datasets number their tasks in
    another order than the benchmark."""

    def __init__(self, root: str, tasks, instructions: dict, start_frac: float = 0.3):
        from vlmrl.flexpi import data as D
        self.items, self.env_names = [], []
        for suite, tid in tasks:
            text = instructions[f"{suite}:{tid}"]
            n = len(self.items)
            for e in D.meta(root, suite)["episodes"]:
                if text in e["tasks"]:
                    self.items.append((suite, tid, e["episode_index"], int(e["length"]), text))
            assert len(self.items) > n, f"no dataset episodes for {suite}:{tid} ({text!r})"
            self.env_names.append(f"{suite}:{tid}")
        self.start_frac, self.weights = start_frac, None

    def sample(self, n, rng):
        out = []
        for i in rng.integers(len(self.items), size=n):
            suite, tid, ep, length, text = self.items[int(i)]
            t = int(rng.integers(max(1, int(length * self.start_frac))))
            out.append({"suite": suite, "task_id": tid, "episode": ep, "t": t, "env_name": f"{suite}:{tid}",
                        "instruction": text})
        return out


def make_libero_wam(wam_url: str = "http://localhost:8780", dataset_root: str = "", role: str = "train",
                    start_frac: float = 0.3, **libero_kwargs) -> EnvBundle:
    """``env=libero_wam``. Every other keyword is a ``vlmrl.envs.libero.LiberoConfig`` field (the simulator for
    evaluation)."""
    if role == "eval":
        return make_libero(**libero_kwargs)
    from vlmrl.envs.remote import RemoteWAM
    from vlmrl.envs.world_model import WorldModelVecEnv
    kw = {k: v for k, v in libero_kwargs.items() if k != "object_text"}
    sim = make_libero(object_text=False, **kw)                   # instructions, interface, eval starts
    starts = DatasetStarts(dataset_root, parse_tasks(kw.get("train_tasks", ["libero_spatial:0-6"])),
                           sim.train_sampler.instructions, start_frac)
    return EnvBundle(make_vec_env=lambda: WorldModelVecEnv(RemoteWAM(wam_url), carry_keys=("env_name",),
                                                           extra_keys=("moved", "goal_sim")),
                     interface=LiberoTextInterface(sim.interface.max_delta, True, object_text=False),
                     train_sampler=starts, eval_sampler=sim.eval_sampler, max_turns=sim.max_turns)
