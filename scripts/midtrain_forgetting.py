"""Forgetting checks for mid-training (docs/training/midtraining.md): general spatial benchmarks before and after,
answered greedily by a vLLM server with each LoRA adapter.

* **CV-Bench** (nyu-visionx/CV-Bench, 2,638 multiple-choice questions: 2D count and relation on ADE20K / COCO, 3D
  depth and distance on Omni3D): accuracy per task, and CV-Bench's score (the mean of the 2D accuracy, itself the
  mean over its two sources, and the 3D accuracy).
* **RoboSpatial-Home** (chanhee-luke/RoboSpatial-Home, 350 questions): configuration and compatibility (yes / no) and
  context (a point that must fall in the annotated free-space mask).

``prepare`` stores both in the SFT shard format (``<bench>.jsonl`` + ``<bench>.npz``; needs ``datasets``), ``eval``
needs only a running vLLM server (``scripts/launch_vllm.sh <model> <port> <gpu>``, LoRA enabled):

    uv run --with datasets --with pillow python scripts/midtrain_forgetting.py prepare --out data/mid/bench
    python scripts/midtrain_forgetting.py eval --bench data/mid/bench --url http://localhost:8011 \\
        --model Qwen/Qwen3.5-4B --adapters base=base m1=s3://.../ckpt_sft --out forgetting.json
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

LETTER = "Answer with the option's letter from the given choices directly."
YESNO = "Answer yes or no."


def _png(img) -> bytes:
    f = io.BytesIO()
    img.save(f, format="PNG")
    return f.getvalue()


def _jpeg(img) -> bytes:
    f = io.BytesIO()
    img.convert("RGB").save(f, format="JPEG", quality=95)
    return f.getvalue()


def prepare(out: str):
    from datasets import load_dataset
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from midtrain_collect import save
    os.makedirs(out, exist_ok=True)
    frames, recs = [], []
    for ex in load_dataset("nyu-visionx/CV-Bench", split="test"):
        frames.append(_jpeg(ex["image"]))
        recs.append({"bench": "cvbench", "task": ex["task"], "type": ex["type"], "source": ex["source"],
                     "prompt": ex["prompt"], "answer": ex["answer"], "frame": len(frames) - 1})
    save(out, "cvbench", recs, frames)
    print(f"cvbench: {len(recs)}", flush=True)
    frames, recs = [], []
    for split in ("configuration", "compatibility", "context"):
        for ex in load_dataset("chanhee-luke/RoboSpatial-Home", split=split):
            frames.append(_jpeg(ex["img"]))
            r = {"bench": "robospatial", "task": split, "prompt": ex["question"], "answer": ex["answer"],
                 "frame": len(frames) - 1}
            if split == "context":
                frames.append(_png(ex["mask"].convert("L")))
                r["mask"] = len(frames) - 1
            recs.append(r)
    save(out, "robospatial", recs, frames)
    print(f"robospatial: {len(recs)}", flush=True)


# ----------------------------------------------------------------------------- scoring
def letter(text: str) -> str | None:
    """The chosen option of a reply: a bare letter ("C", "(C) 1", "C."), "the answer is (X)", else the last "(X)"
    (models that explain first end with their choice); None otherwise (an article "A" is not an answer)."""
    t = (text or "").strip()
    m = re.fullmatch(r"\(?([A-F])\)?\.?", t) or re.match(r"\(([A-F])\)", t) or re.match(r"([A-F])[.):](\s|$)", t) \
        or re.search(r"answer\s*(?:is|:)?\s*\**\s*\(?([A-F])\)", t, re.I)
    if m:
        return m.group(1)
    allp = re.findall(r"\(([A-F])\)", t)
    return allp[-1] if allp else None


def yes_no(text: str) -> str | None:
    """Yes / no: the reply's first word if it is one, "the answer is ...", else the last yes / no in it."""
    t = (text or "").lower()
    m = re.match(r"\W*(yes|no)\b", t) or re.search(r"answer\s*(?:is|:)?\s*\**\s*(yes|no)\b", t)
    if m:
        return m.group(1)
    allw = re.findall(r"\b(yes|no)\b", t)
    return allw[-1] if allw else None


def first_point(text: str) -> tuple[float, float] | None:
    """The first (x, y) of a reply: fractions of the image, or 0-1000 coordinates (Qwen-VL's grounding)."""
    m = re.search(r"[\(\[]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\)\]]", text or "")
    if not m:
        return None
    x, y = float(m.group(1)), float(m.group(2))
    if x > 1.0 or y > 1.0:
        x, y = x / 1000.0, y / 1000.0
    return x, y


def score(rec: dict, reply: str, mask: np.ndarray | None = None) -> bool:
    if rec["bench"] == "cvbench":
        return letter(reply) == rec["answer"].strip("()")
    if rec["task"] in ("configuration", "compatibility"):
        return yes_no(reply) == rec["answer"].strip().lower().rstrip(".")
    p = first_point(reply)
    if p is None or mask is None:
        return False
    mask = mask[..., 0] if mask.ndim == 3 else mask           # stored as an image: any channel
    h, w = mask.shape
    x, y = int(np.clip(p[0] * w, 0, w - 1)), int(np.clip(p[1] * h, 0, h - 1))
    return bool(mask[y, x] > 0)


def summarize(rows: list[dict]) -> dict:
    """Accuracy per benchmark task, CV-Bench's score and RoboSpatial-Home's mean over its three tasks."""
    by: dict[str, list[bool]] = {}
    for r in rows:
        by.setdefault(f"{r['bench']}/{r['task']}", []).append(r["ok"])
        if r["bench"] == "cvbench":
            by.setdefault(f"cvbench/source/{r['source']}", []).append(r["ok"])
            by.setdefault(f"cvbench/{r['type']}", []).append(r["ok"])
    out = {k: float(np.mean(v)) for k, v in sorted(by.items())}
    out.update({f"n/{k}": len(v) for k, v in sorted(by.items())})
    src2d = [out[k] for k in out if k.startswith("cvbench/source/") and k.split("/")[-1].lower() != "omni3d"]
    if src2d and "cvbench/3D" in out:
        out["cvbench/score"] = float(np.mean([np.mean(src2d), out["cvbench/3D"]]))
    rs = [out[f"robospatial/{t}"] for t in ("configuration", "compatibility", "context") if f"robospatial/{t}" in out]
    if rs:
        out["robospatial/mean"] = float(np.mean(rs))
    return out


# ----------------------------------------------------------------------------- evaluation
def _fetch(uri: str, cache: str) -> str:
    if not uri.startswith("s3://"):
        return uri
    import subprocess
    dst = os.path.join(cache, re.sub(r"[^A-Za-z0-9]+", "_", uri)[-120:])
    if not os.path.exists(os.path.join(dst, "adapter_model.safetensors")):
        subprocess.run(["aws", "s3", "cp", "--recursive", "--only-show-errors", uri.rstrip("/") + "/", dst], check=True)
    return dst


def _post(url: str, path: str, body: dict, timeout: float = 600.0) -> dict:
    import urllib.request
    req = urllib.request.Request(url.rstrip("/") + path, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    return json.loads(raw) if raw.strip().startswith(b"{") else {}


def evaluate(bench_dir: str, url: str, model: str, adapters: dict, out: str, limit: int = 0, workers: int = 32,
             max_tokens: int = 384):
    from PIL import Image
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from vlmrl.midtrain.corpus import load_shards
    shards = load_shards([bench_dir])
    items = [(sh, r) for sh in shards for r in (sh.records[:limit] if limit else sh.records)]
    results = json.load(open(out)) if os.path.exists(out) else {}
    cache = os.environ.get("VLMRL_S3_CACHE") or os.path.expanduser("~/.cache/vlmrl_adapters")

    def ask(name, sh, r):
        img = base64.b64encode(_jpeg(Image.fromarray(sh.frame(r["frame"])))).decode()
        suffix = LETTER if r["bench"] == "cvbench" else (YESNO if r["task"] != "context" else "")
        msg = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}},
                                            {"type": "text", "text": (r["prompt"] + ("" if suffix in r["prompt"]
                                                                                     else " " + suffix)).strip()}]}]
        rep = _post(url, "/v1/chat/completions", {"model": name, "messages": msg, "temperature": 0.0,
                                                  "max_tokens": max_tokens,
                                                  "chat_template_kwargs": {"enable_thinking": False}})
        text = rep["choices"][0]["message"]["content"] or ""
        mask = np.asarray(Image.fromarray(sh.frame(r["mask"]))) if "mask" in r else None
        return {"bench": r["bench"], "task": r["task"], "type": r.get("type"), "source": r.get("source"),
                "ok": score(r, text, mask), "reply": text[:300]}

    for tag, path in adapters.items():
        if tag in results:
            print(f"{tag}: done already", flush=True)
            continue
        name = model
        if path != "base":
            name = tag
            _post(url, "/v1/load_lora_adapter", {"lora_name": tag, "lora_path": _fetch(path, cache)})
        with ThreadPoolExecutor(workers) as ex:
            rows = list(ex.map(lambda x: ask(name, *x), items))
        results[tag] = {"adapter": path, **summarize(rows), "replies": rows}
        print(tag, json.dumps({k: round(v, 3) for k, v in results[tag].items() if isinstance(v, float)}), flush=True)
        with open(out + ".tmp", "w") as f:
            json.dump(results, f, indent=1)
        os.replace(out + ".tmp", out)
        if path != "base":
            _post(url, "/v1/unload_lora_adapter", {"lora_name": tag})
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--out", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--bench", required=True)
    e.add_argument("--url", default="http://localhost:8011")
    e.add_argument("--model", default="Qwen/Qwen3.5-4B")
    e.add_argument("--adapters", nargs="+", required=True, help="tag=<dir | s3:// | base>")
    e.add_argument("--out", required=True)
    e.add_argument("--limit", type=int, default=0, help="questions per benchmark (0 = all)")
    args = p.parse_args()
    if args.cmd == "prepare":
        prepare(args.out)
    else:
        evaluate(args.bench, args.url, args.model, dict(x.split("=", 1) for x in args.adapters), args.out, args.limit)


if __name__ == "__main__":
    main()
