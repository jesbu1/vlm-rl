"""Metaworld through code: the policy writes one program per episode, the harness runs it (``env=metaworld_code``).

A one-turn env for RL on the code writer (ASPIRE's code-as-policy, ``vlmrl.harness.aspire_metaworld``). The prompt is
the instruction plus the primitive API and, optionally, the skill library (``library``: its functions' signatures and
docstrings, or their source); the reply is a program in a ```python block. ``step`` runs every program of the batch as
one closed-loop episode in a pool of simulator subprocesses (with a timeout each) and returns ``terminated=True`` with
``info["success"]`` and the final ``mw_progress`` / ``mw_obj_dist`` / ``object_offset`` / ``goal_offset`` in the
observation extras, so the Metaworld rewards (``success``, ``pref_mw_obj``) work unchanged. A reply without a valid
program (no code block, a syntax error, a forbidden import) is an invalid action; a program that crashes or times out
is marked ``info["invalid"]`` and the rollout ends it as ``invalid`` too, so it ranks below every valid one.

Use ``max_turns=1`` (the default here), ``max_frames=1`` (one sample per episode, trained on the sampled token ids) and
a long ``max_new_tokens``.
"""
from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field

from vlmrl.envs.base import EnvBundle
from vlmrl.harness import aspire_metaworld as H
from vlmrl.types import Obs, StepResult

_FENCE = re.compile(r"```[ \t]*(?:python|py|Python)?[ \t]*\n(.*?)(?:```|\Z)", re.DOTALL)
_API_CALL = re.compile(r"\b(move_to|move_by|open_gripper|close_gripper|get_observation)\s*\(")


def extract_program(text: str) -> str | None:
    """The program in a reply: the last fenced code block (an unclosed one runs to the end), else the whole reply if it
    parses as Python and calls the API; None if there is none."""
    if not text:
        return None
    blocks = [b for b in _FENCE.findall(text) if b.strip()]
    if blocks:
        return blocks[-1].strip("\n")
    t = text.strip()
    if _API_CALL.search(t):
        try:
            compile(t, "<program>", "exec")
            return t
        except SyntaxError:
            return None
    return None


class CodeInterface:
    """The text side: the prompt (API + skill library + rules), the task message, and parsing a reply into a program."""

    INTRO = ("You write a Python program that controls a robot arm in a simulator: a Sawyer arm with a two-finger "
             "gripper above a table, seen from a fixed camera. The program runs once, as the whole episode, and has to "
             "complete the task by calling the functions below; read positions with get_observation(). To pick "
             "something up: open the gripper, move above it, lower until the fingers are around it, close the "
             "gripper, then lift.")

    def __init__(self, library: str = "metaworld", library_docs: str = "signatures", swap_instructions: bool = False):
        assert library_docs in ("signatures", "source"), library_docs
        self.library_src = H.load_library(library)
        self.library_docs, self.swap_instructions = library_docs, swap_instructions
        if self.library_src:
            H.validate(self.library_src, "<library>")      # the library itself must follow the program rules

    def instruction(self, start_state) -> str:
        if start_state.get("instruction"):
            return str(start_state["instruction"])
        from vlmrl.envs.metaworld import task_text
        return task_text(start_state["env_name"], self.swap_instructions)

    def system_prompt(self, start_state) -> str:
        parts = [self.INTRO, "", H.API_DOC.strip()]
        if self.library_src:
            parts += ["", "Skill library (already defined in the program; call these functions directly):",
                      H.library_doc(self.library_src, self.library_docs)]
        parts += ["", H.RULES_DOC.strip(), "", "Reply with the program only, in one ```python code block."]
        return "\n".join(parts)

    def observation_message(self, obs, turn, last, parse_error):
        task = (obs.extras or {}).get("instruction") or ""
        return [{"type": "text", "text": f"Task: {task}\nWrite the program."}]

    def parse_action(self, text):
        code = extract_program(text)
        if code is None:
            return None
        try:
            H.validate(code)
        except ValueError:
            return None
        return code

    def format_action(self, a) -> str:
        return f"```python\n{a}\n```"

    def noop_action(self):
        return ""


# (workers, timeout, vec_factory, env kwargs, warm) -> [ProgramPool, users]: the training env and the eval sets' envs
# share one pool (they never run at the same time)
_POOLS: dict[tuple, list] = {}
_POOLS_LOCK = threading.Lock()


class CodeVecEnv:
    """Programs as actions: ``reset`` remembers the start states, ``step`` runs the given slots' programs in parallel
    (one episode each) and ends them."""

    def __init__(self, library_src: str, workers: int = 8, timeout_s: float = 30.0, vec_factory: str | None = None,
                 env_kwargs: dict | None = None, warm: str = "", instruction=None):
        self.library_src, self.timeout_s = library_src, timeout_s
        self.key = (int(workers), float(timeout_s), vec_factory or "", json.dumps(env_kwargs or {}, sort_keys=True), warm)
        self.instruction = instruction
        self.pool = None
        self.starts: list[dict] = []

    def _pool(self):
        if self.pool is None:
            with _POOLS_LOCK:
                entry = _POOLS.get(self.key)
                if entry is None:
                    w, t, vf, kw, warm = self.key
                    entry = _POOLS[self.key] = [H.ProgramPool(w, timeout_s=t, vec_factory=vf or None,
                                                              env_kwargs=json.loads(kw), warm=warm), 0]
                entry[1] += 1
                self.pool = entry[0]
        return self.pool

    def reset(self, start_states):
        self.starts = list(start_states)
        return [Obs(image=None, extras={"env_name": s.get("env_name"),
                                        "instruction": self.instruction(s) if self.instruction else s.get("instruction")})
                for s in self.starts]

    def step(self, ids, actions):
        jobs = [{"id": int(k), "code": a if isinstance(a, str) else "", "start_state": self.starts[k],
                 "library": self.library_src, "timeout_s": self.timeout_s,
                 "instruction": self.instruction(self.starts[k]) if self.instruction else None}
                for k, a in zip(ids, actions)]
        outs = self._pool().run(jobs)
        res = []
        for k, o in zip(ids, outs):
            success = bool(o.get("task_success"))
            extras = {"env_name": self.starts[k].get("env_name"), "termination": o.get("termination_reason")}
            for key in ("mw_progress", "mw_obj_dist", "object_offset", "goal_offset", "sim_steps"):
                if o.get(key) is not None:
                    extras[key] = o[key]
            info = {"success": success, "invalid": bool(o.get("invalid")) and not success,
                    "termination": o.get("termination_reason"), "error": o.get("error"),
                    "sim_steps": o.get("sim_steps"), "calls": o.get("calls")}
            res.append(StepResult(obs=Obs(image=None, extras=extras), reward=float(success), terminated=True,
                                  truncated=False, info=info))
        return res

    def close(self):
        if self.pool is None:
            return
        with _POOLS_LOCK:
            entry = _POOLS.get(self.key)
            if entry is not None and entry[0] is self.pool:
                entry[1] -= 1
                if entry[1] <= 0:
                    entry[0].close()
                    del _POOLS[self.key]
        self.pool = None


@dataclass
class MetaWorldCodeConfig:
    benchmark: str = "ML10"            # ML10 | ML45 | ML1:<task>
    eval_split: str = "test"           # test = held-out tasks | train
    train_seeds: int = 1               # training variations from this many benchmark seeds (see TaskSampler)
    train_tasks: list[str] | None = None
    library: str = "metaworld"         # skill library in the prompt and the program: metaworld | none | <path>
    library_docs: str = "signatures"   # signatures (+ docstrings) | source
    swap_instructions: bool = False
    workers: int = 8                   # simulator subprocesses
    timeout_s: float = 30.0            # per program (an episode is ~1-3 s of simulation without rendering)
    max_turns: int = 1
    seed: int = 0
    env_kwargs: dict = field(default_factory=dict)   # extra MetaWorldVecEnv kwargs (e.g. gain)
    vec_factory: str | None = None     # "module:callable" instead of Metaworld (tests: vlmrl.harness.fakes:PointMassVecEnv)
    sampler_factory: str | None = None  # "module:callable(benchmark=, split=)" instead of TaskSampler (tests)


def make_metaworld_code(cfg: MetaWorldCodeConfig | None = None, **kw) -> EnvBundle:
    cfg = cfg or MetaWorldCodeConfig(**kw)
    interface = CodeInterface(cfg.library, cfg.library_docs, cfg.swap_instructions)
    if cfg.sampler_factory:
        make_sampler = H._resolve(cfg.sampler_factory)
        train = make_sampler(benchmark=cfg.benchmark, split="train")
        evals = make_sampler(benchmark=cfg.benchmark, split="test" if cfg.eval_split == "test" else "train")
    else:
        from vlmrl.envs.metaworld import TaskSampler
        train = TaskSampler(cfg.benchmark, "train", cfg.seed, n_seeds=cfg.train_seeds, tasks=cfg.train_tasks)
        evals = TaskSampler(cfg.benchmark, cfg.eval_split, cfg.seed,
                            tasks=cfg.train_tasks if cfg.eval_split == "train" else None)
    warm = "" if cfg.vec_factory else cfg.benchmark
    return EnvBundle(
        make_vec_env=lambda: CodeVecEnv(interface.library_src, cfg.workers, cfg.timeout_s, cfg.vec_factory,
                                        cfg.env_kwargs, warm, instruction=interface.instruction),
        interface=interface, train_sampler=train, eval_sampler=evals, max_turns=cfg.max_turns, expert=None)

