"""``env=none``: no environment, for runs that only fine-tune on a dataset (``TrainConfig.sft`` with ``steps=0`` and
``eval_every=0``, e.g. mid-training on a machine without the simulator). Any rollout or evaluation raises."""
from __future__ import annotations

from vlmrl.envs.base import EnvBundle


class _NoEnv:
    def reset(self, start_states):
        raise RuntimeError("env=none has no environment: set steps=0 and eval_every=0 (dataset SFT only)")

    step = reset

    def close(self):
        pass


class _NoStarts:
    def sample(self, n, rng):
        return []


def make_null_env(role: str = "train", **kwargs) -> EnvBundle:
    from vlmrl.envs.libero import LiberoTextInterface
    return EnvBundle(make_vec_env=_NoEnv, interface=LiberoTextInterface(), train_sampler=_NoStarts(),
                     eval_sampler=_NoStarts(), max_turns=1)
