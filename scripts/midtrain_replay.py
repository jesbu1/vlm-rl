"""General vision-language replay for mid-training (paradigm M3, docs/training/midtraining.md): conversations sampled
from public instruction-tuning subsets (HuggingFace's The Cauldron), stored in the SFT corpus's shard format
(``vlmrl.midtrain.corpus``: ``<subset>.jsonl`` conversations whose image entries name frames of ``<subset>.npz``),
the first turn of each sample, images downscaled to at most ``--max-side`` pixels (JPEG).

Subsets on COCO images are left out by default (vqav2, aokvqa, okvqa, cocoqa, visual7w, vsr, tallyqa), so that the
forgetting benchmarks that draw on COCO (CV-Bench) never see their images in training. Needs ``datasets``:

    uv run --with datasets --with pillow python scripts/midtrain_replay.py --out data/mid/replay \\
        --subsets textvqa:3000 textcaps:2000 clevr:3000 ai2d:2000 scienceqa:2000 chartqa:2000 iconqa:2000
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys

import numpy as np

COCO = {"vqav2", "aokvqa", "okvqa", "cocoqa", "visual7w", "vsr", "tallyqa", "localized_narratives"}


def jpeg(img, max_side: int) -> bytes:
    img = img.convert("RGB")
    s = max(img.size)
    if s > max_side:
        img = img.resize((max(1, round(img.width * max_side / s)), max(1, round(img.height * max_side / s))))
    f = io.BytesIO()
    img.save(f, format="JPEG", quality=92)
    return f.getvalue()


def main():
    from datasets import load_dataset
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from midtrain_collect import save
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subsets", nargs="+", required=True, help="name:count")
    p.add_argument("--out", required=True)
    p.add_argument("--max-side", type=int, default=512)
    p.add_argument("--allow-coco", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for spec in a.subsets:
        name, n = spec.split(":")
        if name in COCO and not a.allow_coco:
            raise SystemExit(f"{name} is built on COCO images (CV-Bench draws on COCO); pass --allow-coco to use it")
        ds = load_dataset("HuggingFaceM4/the_cauldron", name, split="train", streaming=True)
        ds = ds.shuffle(seed=a.seed, buffer_size=5000)
        frames, recs = [], []
        for ex in ds:
            if len(recs) >= int(n):
                break
            imgs, texts = ex.get("images") or [], ex.get("texts") or []
            if len(imgs) != 1 or not texts:                      # single-image samples, the first turn
                continue
            t = texts[0]
            frames.append(jpeg(imgs[0], a.max_side))
            recs.append({"source": f"cauldron/{name}", "messages": [
                {"role": "user", "content": [{"type": "image", "frame": len(frames) - 1},
                                             {"type": "text", "text": t["user"]}]},
                {"role": "assistant", "content": [{"type": "text", "text": t["assistant"]}]}]})
        save(a.out, name, recs, frames)
        print(f"{name}: {len(recs)} conversations, {sum(map(len, frames)) / 2**20:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
