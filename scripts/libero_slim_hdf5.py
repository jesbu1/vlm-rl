"""Slim copies of LIBERO's demonstration files for cloud jobs: only what the simulator server reads from them
(``vlmrl.flexpi.server``: every demonstration's ``states``, ``obs/ee_pos`` and ``actions``; no images), about 1% of
the size. Same layout (``<suite>/<task>_demo.hdf5``, ``data/demo_<k>/...``), so ``--hdf5-dir`` takes either.

    python scripts/libero_slim_hdf5.py --src <LIBERO hdf5 dir> --out <slim dir> --suites libero_spatial libero_object
"""
from __future__ import annotations

import argparse
import glob
import os

KEEP = ("states", "obs/ee_pos", "actions")


def slim(src: str, dst: str) -> int:
    import h5py
    n = 0
    with h5py.File(src, "r") as f, h5py.File(dst + ".tmp", "w") as g:
        for k in f["data"].keys():
            for key in KEEP:
                g.create_dataset(f"data/{k}/{key}", data=f["data"][k][key][:], compression="gzip")
            n += 1
        for a, v in f["data"].attrs.items():
            g["data"].attrs[a] = v
    os.replace(dst + ".tmp", dst)
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10",
                                                    "libero_90"])
    a = p.parse_args()
    for s in a.suites:
        os.makedirs(os.path.join(a.out, s), exist_ok=True)
        for f in sorted(glob.glob(os.path.join(a.src, s, "*_demo.hdf5"))):
            dst = os.path.join(a.out, s, os.path.basename(f))
            if os.path.exists(dst):
                continue
            print(s, os.path.basename(f), slim(f, dst), "demos", flush=True)


if __name__ == "__main__":
    main()
