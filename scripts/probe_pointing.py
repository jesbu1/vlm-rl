"""How well does a VLM point at LIBERO's goal objects? Asks a model (HF, greedy) to point to each frame's goal
objects and targets on collected mid-training frames (``scripts/midtrain_collect.py``: their exact image points and
boxes come from the simulator), and scores the reply: the distance to the true point (fraction of the image side)
and whether it falls inside the object's box. Replies are parsed in the formats VLMs use: Qwen-VL's JSON
(``point_2d``, 0-1000), Molmo's ``<point x=".." y="..">`` (percent) and ``points`` tags, plain ``(x, y)`` (fractions
or pixels of the 256-pixel frame).

    python scripts/probe_pointing.py --model allenai/Molmo3-4B --episodes <data>/demos --frames 200 --out p.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SIZE = 256


def parse_point(text: str, size: int = SIZE) -> tuple[float, float] | None:
    """The first point of a reply, as fractions of the image (x right, y down)."""
    t = text or ""
    m = re.search(r'"point_2d"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', t)
    if m:
        return float(m.group(1)) / 1000, float(m.group(2)) / 1000
    m = re.search(r'x\d*\s*=\s*"([\d.]+)"\s*y\d*\s*=\s*"([\d.]+)"', t)
    if m:
        return float(m.group(1)) / 100, float(m.group(2)) / 100
    m = re.search(r"[\(\[]\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*[\)\]]", t)
    if m:
        x, y = float(m.group(1)), float(m.group(2))
        if x <= 1 and y <= 1:
            return x, y
        if x <= 100 and y <= 100 and "%" in t:
            return x / 100, y / 100
        return (x / 1000, y / 1000) if max(x, y) > size else (x / size, y / size)
    return None


def frames(episodes, n: int, seed: int = 0):
    """``n`` (image, entity) pairs: frames of the collected episodes and one goal object or target with a box."""
    from vlmrl.midtrain.corpus import load_shards
    rng = np.random.default_rng(seed)
    pool = []
    for sh in load_shards(episodes):
        for ri, r in enumerate(sh.records):
            for t, tu in enumerate(r["turns"]):
                for e in tu["extras"]["facts"]["entities"]:
                    if e.get("box") and e.get("px") and e["kind"] != "region":
                        pool.append((sh, tu["frame"], e, r["start"]["env_name"]))
    for i in rng.choice(len(pool), size=min(n, len(pool)), replace=False):
        sh, f, e, task = pool[int(i)]
        yield sh.frame(f), e, task


def main():
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--episodes", nargs="+", required=True)
    p.add_argument("--frames", type=int, default=200)
    p.add_argument("--prompt", default="Point to the {name}.")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
    rows = []
    for img, e, task in frames(a.episodes, a.frames):
        msgs = [{"role": "user", "content": [{"type": "image", "image": Image.fromarray(img)},
                                             {"type": "text", "text": a.prompt.format(name=e["name"])}]}]
        inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                       return_tensors="pt").to("cuda")
        head = hasattr(proc, "post_process_grounding")             # a pointing head (Molmo3): points as tokens
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=64, do_sample=False,
                                 **({"return_dict_in_generate": True} if head else {}))
        seq = out.sequences if head else out
        new = seq[0, inp["input_ids"].shape[1]:]
        text = proc.decode(new, skip_special_tokens=False)
        pt = parse_point(text)
        if pt is None and head:
            try:                                                    # fractions of the image, (x, y)
                tags = proc.post_process_grounding([new.tolist()], out.grounding, inp)[0]
                pts = next(t for t in tags if t.get("type") == "points")["points"]
                pt = tuple(float(v) for v in np.asarray(pts, float).reshape(-1, 2)[0])
            except Exception as err:                                # (not `e`: the entity's name below)
                text += f" [post_process_grounding: {err!r}]"
        b = e["box"]
        rows.append({"task": task, "name": e["name"], "reply": text[:200], "point": pt, "true": e["px"],
                     "dist": float(np.hypot(pt[0] - e["px"][0], pt[1] - e["px"][1])) if pt else None,
                     "in_box": bool(pt and b[0] <= pt[0] <= b[2] and b[1] <= pt[1] <= b[3])})
    d = [r["dist"] for r in rows if r["dist"] is not None]
    res = {"model": a.model, "n": len(rows), "parsed": len(d) / max(1, len(rows)),
           "in_box": float(np.mean([r["in_box"] for r in rows])) if rows else 0.0,
           "median_dist": float(np.median(d)) if d else None, "rows": rows}
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}), flush=True)
    print(json.dumps(rows[:5], indent=1))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
