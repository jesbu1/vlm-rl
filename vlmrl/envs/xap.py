"""Writing policy code as a one-turn environment (X-as-Policies on Metaworld), for RL on the code writer.

The prompt is what X-as-Policies' EvolutionLoop asks a model for its first program
(``vlmrl.harness.xap_metaworld.write_prompt``: the program contract, the Metaworld facts and controls, the task's
instruction); the reply is the program. ``step`` runs each program as one closed-loop episode in the simulator, in
worker subprocesses (``vlmrl.harness.runner``), and ends the episode (``terminated=True``). Its observation extras carry
Metaworld's final ``mw_progress``, ``mw_obj_dist`` and the object / goal offsets, and its info ``success``, so the
rewards written for the turn-by-turn env (``success``, ``pref_mw_obj``) work unchanged. A reply without a program the
harness's audit accepts is an invalid reply (``parse_action`` returns None); a program that raises, overruns a
deadline, breaks the action contract, or kills or hangs its worker is invalid too (``info["invalid"]``: the rollout ends
it as ``"invalid"``, and ``pref_mw_obj`` ranks it last).

    env=xap_metaworld  env_kwargs={benchmark: ML10, train_seeds: 10}  max_frames=1  max_new_tokens=4096

Start states are the Metaworld env's (``TaskSampler``: training variations for training, the held-out split for
eval sets with ``eval_split: test``), so eval sets are the same episodes as for the turn-by-turn policies. A group's
replies share the start state (and the prompt, which is per task: programs read positions from their observation).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vlmrl.envs.base import EnvBundle
from vlmrl.types import Obs, StepResult

@dataclass
class XAPConfig:
    benchmark: str = "ML10"            # ML1:<task> | ML10 | ML45
    eval_split: str = "test"           # test = held-out tasks (ML10 / ML45) | train
    seed: int = 0
    train_seeds: int = 10              # training variations from this many benchmark seeds (as the recipe)
    train_tasks: list[str] | None = None
    form: str = "freeform"             # freeform | one of x_harness's structured forms (coro, rules, bt, pddl, rekep)
    gain: float = 0.5                  # waypoint controller gain (as MetaWorldConfig)
    move_max_steps: int = 150          # env steps one move primitive may take
    base_policy: dict | None = None    # e.g. {kind: wam, checkpoint: <wam.pt>}: adds the "policy" control
    workers: int = 0                   # episode worker processes (0: cpu count - 4, at most 32)
    timeout_s: float = 120.0           # hard wall-clock limit per episode (the worker is killed)
    mem_gb: float = 8.0                # address-space cap per worker (0 = none; none with a base_policy)
    deadlines: dict = field(default_factory=dict)   # per-call program deadlines (s), over xap_metaworld.DEADLINES
    episode_budget_s: float = 30.0     # the program's own seconds per episode
    skill_cards: str = ""              # an x_harness SkillCardLibrary JSON whose cards the prompt shows ("" = none)
    sampler: str = "vlmrl.envs.metaworld:TaskSampler"
    sim: dict | None = None            # simulator spec for the workers (None: xap_metaworld.default_sim)
    max_turns: int = 1


class XAPInterface:
    """Prompt = the harness's first-draft request for the episode's task; reply = a program (``check_program``)."""

    def __init__(self, benchmark, form: str = "freeform", skill_cards=None):
        self.benchmark, self.form, self.skill_cards = benchmark, form, skill_cards
        self._prompts: dict[str, str] = {}

    def prompt(self, task: str) -> str:
        if task not in self._prompts:
            from vlmrl.harness.xap_metaworld import write_prompt
            self._prompts[task] = write_prompt(self.benchmark, task, form=self.form, skill_cards=self.skill_cards)
        return self._prompts[task]

    def system_prompt(self, start_state):
        from vlmrl.harness.xap_metaworld import SYSTEM
        return SYSTEM

    def observation_message(self, obs, turn, last, parse_error):
        return [{"type": "text", "text": self.prompt(obs.extras["env_name"])}]

    def parse_action(self, text):
        from vlmrl.harness.xap_metaworld import check_program
        return check_program(text, self.form)

    def noop_action(self):
        return ""

    def format_action(self, a) -> str:
        return f"```python\n{a}```"


class ProgramVecEnv:
    """``reset`` records the start states; ``step`` runs the programs (one per slot) in the worker pool and returns
    each episode's end. A ``VecEnv`` whose action is policy code."""

    def __init__(self, cfg: XAPConfig, pool=None):
        from vlmrl.harness import runner
        from vlmrl.harness.xap_metaworld import default_sim
        import os
        self.cfg = cfg
        self.sim = cfg.sim or default_sim(cfg.benchmark, cfg.seed, cfg.gain, cfg.move_max_steps)
        n = cfg.workers or max(1, min(32, (os.cpu_count() or 8) - 4))
        self._own = pool is None
        mem = 0.0 if cfg.base_policy else cfg.mem_gb          # CUDA (a WAM base policy) reserves more address space
        self.pool = pool or runner.shared_pool("vlmrl.harness.xap_metaworld:run_program", n, cfg.timeout_s, mem)
        self.starts: list[dict] = []

    def reset(self, start_states):
        self.starts = [dict(s) for s in start_states]
        return [Obs(extras={"env_name": s["env_name"]}) for s in self.starts]

    def _job(self, k: int, source: str) -> dict:
        c = self.cfg
        return {"start_state": self.starts[k], "source": source, "sim": self.sim, "base_policy": c.base_policy,
                "form": c.form, "deadlines": dict(c.deadlines or {}), "episode_budget_s": c.episode_budget_s,
                "move_max_steps": c.move_max_steps}

    def run(self, jobs: list[dict]) -> list[dict]:
        """Episode results for jobs. A job that overran the hard timeout is an invalid episode (the program hung in
        something its deadlines could not interrupt). A dead worker or an exception outside the program (the
        simulator, our code) is retried once on a fresh worker; a job whose worker dies again is invalid, unless so
        many do that the setup must be at fault; a second exception is raised. Neither is ever scored quietly."""
        out = self.pool.map(jobs)
        again = [i for i, r in enumerate(out) if r.get("error") in ("crash", "exception")]
        if again:
            for i, r in zip(again, self.pool.map([jobs[i] for i in again])):
                out[i] = r
        errors = [r for r in out if r.get("error") == "exception"]
        if errors:
            raise RuntimeError(f"policy-code episodes failed outside the programs: {errors[0].get('message')}")
        crashed = sum(r.get("error") == "crash" for r in out)
        if crashed > max(2, 0.25 * len(out)):
            raise RuntimeError(f"{crashed} of {len(out)} episode workers died twice: the setup, not the programs")
        return [r["ok"] if "ok" in r else self._failed(j, r) for j, r in zip(jobs, out)]

    @staticmethod
    def _failed(job: dict, r: dict) -> dict:
        return {"success": False, "status": r["error"], "invalid": True, "program_error": r.get("message"),
                "env_steps": 0, "n_actions": 0, "progress": 0.0, "mw_progress": 0.0, "mw_obj_dist": 0.0,
                "object_offset": None, "goal_offset": None, "env_name": job["start_state"]["env_name"], "actions": []}

    def step(self, ids, actions):
        from vlmrl.harness.xap_metaworld import report
        ids = list(ids)
        results = self.run([self._job(k, a or "") for k, a in zip(ids, actions)])
        out = []
        for res in results:
            measures = {"mw_progress": res["mw_progress"], "mw_obj_dist": res["mw_obj_dist"],
                        "object_offset": res["object_offset"], "goal_offset": res["goal_offset"]}
            # an invalid program's episode keeps no Metaworld measures, like a reply without a program: every invalid
            # reply ranks last and ties with the others (pref_mw_obj reads the final state's measures next)
            extras = {"env_name": res["env_name"], "xap_progress": res["progress"],
                      **({} if res["invalid"] else measures)}
            info = {"success": bool(res["success"]), "invalid": bool(res["invalid"]), "status": res["status"],
                    "program_error": res.get("program_error"), "env_steps": res["env_steps"],
                    "n_actions": res["n_actions"], "report": report(res), **{f"final_{k}": v for k, v in measures.items()}}
            out.append(StepResult(obs=Obs(extras=extras), reward=float(res["success"]), terminated=True, info=info))
        return out

    def close(self):
        if self._own:
            from vlmrl.harness import runner
            runner.release(self.pool)
            self._own = False


def make_xap_metaworld(cfg: XAPConfig | None = None, **kw) -> EnvBundle:
    cfg = cfg or XAPConfig(**kw)
    from vlmrl.harness.runner import resolve
    from vlmrl.harness.xap_metaworld import MetaWorldBenchmark
    bench = MetaWorldBenchmark(cfg.benchmark, policy=cfg.base_policy, seed=cfg.seed, train_seeds=cfg.train_seeds,
                               sampler=cfg.sampler, move_max_steps=cfg.move_max_steps, train_tasks=cfg.train_tasks)
    cards = None
    if cfg.skill_cards:
        from x_harness.tools.skill_cards import SkillCardLibrary
        from vlmrl.remote import local_copy
        cards = SkillCardLibrary(local_copy(cfg.skill_cards))
    S = resolve(cfg.sampler)
    return EnvBundle(
        make_vec_env=lambda: ProgramVecEnv(cfg),
        interface=XAPInterface(bench, cfg.form, cards),
        train_sampler=bench.train_sampler,
        eval_sampler=S(cfg.benchmark, cfg.eval_split, cfg.seed,
                       tasks=cfg.train_tasks if cfg.eval_split == "train" else None),
        max_turns=cfg.max_turns,
    )
