"""Paraphrased motion rationales (a variant of paradigm M1, docs/training/midtraining.md): an LLM rewrites each
templated rationale of the collected episodes in its own words, keeping the facts; a rewrite that drops an entity,
changes a direction or the gripper, or adds a number is rejected and the template kept. Writes a sidecar
``<shard>.para.jsonl`` next to each shard (``{"record": i, "para": [one rationale per turn, or null]}``), which the
corpus uses with ``sft.paraphrase=true``. Needs a vLLM (OpenAI-compatible) server:

    python scripts/midtrain_paraphrase.py --episodes <data>/demos <data>/straight --url http://localhost:8011
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PROMPT = ("Rewrite this note a robot wrote before moving its gripper, in your own words, as two to four short "
          "sentences. Keep every fact exactly: the same objects (with the same names), what the gripper holds or "
          "touches, where things are, the directions of the motion and what the gripper does (open, close, keep). "
          "Do not add numbers or facts. Write only the rewritten note.\n\nNote: {text}")
DIRS = ("right", "left", "up", "down", "toward the camera", "away from the camera", "nearer the camera",
        "farther from the camera", "above", "below")


def _dirs(t: str) -> set:
    t = t.lower()
    return {d for d in DIRS if re.search(rf"\b{d}\b", t)}


def _grip(t: str) -> set:
    t = t.lower()
    return {g for g, pat in (("close", r"\bclos(e|es|ing)\b"), ("open", r"\bopen(s|ing)?\b")) if re.search(pat, t)}


def _numbers(t: str) -> set:
    return set(re.findall(r"\d+(?:\.\d+)?", t))


def accept(template: str, para: str, names) -> bool:
    """A rewrite keeps the facts: every entity named in the template, the same directions and gripper words, no new
    numbers, two to four sentences, no JSON."""
    p = " ".join((para or "").split())
    if not p or "{" in p or len(p) > 2 * len(template) + 80:
        return False
    if not 2 <= len(re.findall(r"[.!?](?=\s|$)", p)) <= 4:
        return False
    if any(n in template.lower() and n not in p.lower() for n in names):
        return False
    return _dirs(template) == _dirs(p) and _grip(template) == _grip(p) and _numbers(p) <= _numbers(template)


def _chat(url: str, model: str, text: str) -> str:
    import urllib.request
    body = {"model": model, "messages": [{"role": "user", "content": PROMPT.format(text=text)}],
            "temperature": 0.7, "max_tokens": 200, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"] or ""


def main():
    from vlmrl.envs.libero import LiberoTextInterface
    from vlmrl.midtrain.corpus import load_shards
    from vlmrl.types import Obs
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", nargs="+", required=True)
    p.add_argument("--url", default="http://localhost:8011")
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--workers", type=int, default=64)
    a = p.parse_args()
    itf = LiberoTextInterface(object_text=True, reason="motion")
    for sh in load_shards(a.episodes):
        out = sh.base + ".para.jsonl"
        if os.path.exists(out):
            continue
        jobs = []
        for ri, r in enumerate(sh.records):
            if not r["success"]:
                continue
            for t, tu in enumerate(r["turns"]):
                obs = Obs(image=None, state=np.asarray(tu["state"], np.float32), extras=tu["extras"])
                names = [e["name"] for e in tu["extras"]["facts"]["entities"]] + \
                        [e["phrase"] for e in tu["extras"]["facts"]["entities"]]
                jobs.append((ri, t, itf.motion_rationale(np.asarray(tu["action"], float), obs), names))
        with ThreadPoolExecutor(a.workers) as ex:
            paras = list(ex.map(lambda j: _chat(a.url, a.model, j[2]), jobs))
        by: dict = {}
        ok = 0
        for (ri, t, tmpl, names), para in zip(jobs, paras):
            good = accept(tmpl, para, names)
            ok += good
            by.setdefault(ri, [None] * len(sh.records[ri]["turns"]))[t] = " ".join(para.split()) if good else None
        with open(out + ".tmp", "w") as f:
            for ri, ps in sorted(by.items()):
                f.write(json.dumps({"record": ri, "para": ps}) + "\n")
        os.replace(out + ".tmp", out)
        print(f"{os.path.basename(sh.base)}: {ok}/{len(jobs)} rewrites kept", flush=True)


if __name__ == "__main__":
    main()
