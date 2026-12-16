"""A figure of one branch group: per branch, the real and the imagined agentview (and wrist) at a few frames.

    python scripts/cosmos_viz.py --group <groups>/<name>.npz --imagined <imagined dir> --out fig.jpg
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vlmrl.cosmos.canvas import LAYOUTS  # noqa: E402
from vlmrl.cosmos.data import Group, decode_jpeg  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", required=True)
    p.add_argument("--imagined", required=True)
    p.add_argument("--frames", type=int, nargs="+", default=[0, 5, 10])
    p.add_argument("--cameras", nargs="+", default=["agentview", "robot0_eye_in_hand"])
    p.add_argument("--branches", type=int, nargs="+", default=None)
    p.add_argument("--height", type=int, default=120)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from PIL import Image
    g = Group.load(a.group)
    name = os.path.splitext(os.path.basename(a.group))[0]
    with np.load(os.path.join(a.imagined, name + ".npz")) as z:
        layout = LAYOUTS[str(z["layout"])]
        imag = {c: z[f"imag_{c}"] for c in a.cameras if f"imag_{c}" in z.files}
    rows = []
    for j in (a.branches or range(g.K)):
        for which in ("real", "imag"):
            cells = []
            for c in imag:
                s = layout.slot(c)
                real = g.frames(f"{c}_{s.w}x{s.h}")
                F = len(imag[c]) // g.K
                for f in a.frames:
                    im = real[j, f] if which == "real" else decode_jpeg(imag[c][j * F + f])
                    w = int(round(im.shape[1] * a.height / im.shape[0]))
                    cells.append(np.asarray(Image.fromarray(im).resize((w, a.height))))
                    cells.append(np.full((a.height, 4, 3), 255, np.uint8))
            row = np.concatenate(cells, 1)
            rows += [row, np.full((2 if which == "real" else 8, row.shape[1], 3), 255, np.uint8)]
    Image.fromarray(np.concatenate(rows, 0)).save(a.out, quality=90)
    print(a.out, [str(k) for k in g["kinds"]], g.contact().tolist())


if __name__ == "__main__":
    main()
