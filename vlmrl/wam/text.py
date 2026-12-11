"""Instruction embeddings: the WAM is conditioned on the task's instruction text (``metaworld.task_text``), embedded once
by a frozen sentence encoder and stored in the checkpoint as a table, so the model needs no text model at run time and
a held-out task gets its own (never trained) instruction rather than an untrained task id."""
from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np

DEFAULT_TEXT_MODEL = "sentence-transformers/all-MiniLM-L12-v2"


def hashed_embedding(texts: Sequence[str], dim: int = 384) -> np.ndarray:
    """A deterministic stand-in (unit vectors seeded by the text's hash): for tests and machines without the model."""
    out = []
    for t in texts:
        seed = int.from_bytes(hashlib.sha1(t.encode()).digest()[:8], "little")
        v = np.random.default_rng(seed).normal(size=dim)
        out.append(v / np.linalg.norm(v))
    return np.stack(out).astype(np.float32)


def embed_texts(texts: Sequence[str], model_name: str | None = DEFAULT_TEXT_MODEL, device: str = "cpu") -> np.ndarray:
    """Mean-pooled, L2-normalised sentence embeddings [len(texts), dim]; ``model_name=None``: ``hashed_embedding``."""
    if not model_name:
        return hashed_embedding(texts)
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    with torch.no_grad():
        b = tok(list(texts), padding=True, truncation=True, return_tensors="pt").to(device)
        h = model(**b).last_hidden_state
        m = b["attention_mask"][..., None].float()
        e = (h * m).sum(1) / m.sum(1)
        e = torch.nn.functional.normalize(e, dim=-1)
    return e.cpu().numpy().astype(np.float32)


def instruction_table(model_name: str | None = DEFAULT_TEXT_MODEL, device: str = "cpu") -> dict[str, np.ndarray]:
    """{instruction: embedding} for every Metaworld task's instruction (all 50 tasks)."""
    from vlmrl.envs.metaworld import TASK_TEXT
    texts = sorted(set(TASK_TEXT.values()))
    return dict(zip(texts, embed_texts(texts, model_name, device)))
