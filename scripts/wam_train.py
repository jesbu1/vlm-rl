"""Train the WAM's VAE, the WAM, or fine-tune a WAM checkpoint (``vlmrl/wam/train.py``). Settings are ``key=value``
overrides of ``VAETrainConfig`` / ``WAMTrainConfig`` (nested: ``model.d_model=384``, ``vae.latent_channels=8``);
``data=`` takes globs (comma-separated), ``tasks=`` benchmark names or task names (``MT10``, ``ML10``, ``ML45``,
``push,reach``).

    python scripts/wam_train.py vae data='data/wam/train/*.npz' out=runs/wam/vae.pt steps=20000
    python scripts/wam_train.py wam data='data/wam/train/*.npz' vae=runs/wam/vae.pt tasks=ML10 out=runs/wam/ml10
    python scripts/wam_train.py finetune init=runs/wam/ml10/wam.pt data='new/*.npz' out=runs/wam/ml10_ft steps=5000
"""
from __future__ import annotations

import dataclasses
import glob
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _globs(v: str) -> list[str]:
    out = []
    for g in str(v).split(","):
        hits = sorted(glob.glob(os.path.expanduser(g)))
        out += [h for h in hits if h.endswith(".npz") and not h.endswith(".tmp.npz")] if hits else [g]   # not partial
    return out


def apply(cfg, overrides: list[str]):
    for kv in overrides:
        key, _, val = kv.partition("=")
        if key == "data":
            v = _globs(val)
        elif key == "tasks":
            from vlmrl.wam.data import resolve_tasks
            v = resolve_tasks(val) if val not in ("", "null", "None") else None
        else:
            v = yaml.safe_load(val)
        obj, parts = cfg, key.split(".")
        for p in parts[:-1]:
            obj = getattr(obj, p)
        assert parts[-1] in {f.name for f in dataclasses.fields(obj)}, f"unknown setting {key}"
        setattr(obj, parts[-1], v)
    return cfg


def main():
    from vlmrl.wam.train import VAETrainConfig, WAMTrainConfig, finetune, train_vae, train_wam
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "vae":
        print(train_vae(apply(VAETrainConfig(), rest)))
    elif cmd == "wam":
        print(train_wam(apply(WAMTrainConfig(), rest)))
    elif cmd == "finetune":
        kw = dict(kv.partition("=")[::2] for kv in rest)
        init, data, out = kw.pop("init"), _globs(kw.pop("data")), kw.pop("out")
        print(finetune(init, data, out, **{k: yaml.safe_load(v) for k, v in kw.items()}))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
