"""Local copies of ``s3://`` inputs (a WAM checkpoint, an offline dataset), fetched once with the AWS CLI and cached, so
re-runs and resumes on the same machine reuse them. Local paths pass through unchanged (``~`` expanded)."""
from __future__ import annotations

import os
import shutil
import subprocess


def cache_root() -> str:
    return os.path.expanduser(os.environ.get("VLMRL_S3_CACHE", "~/.cache/vlmrl/s3"))


def local_copy(uri: str) -> str:
    """A local path for ``uri``. ``s3://b/k`` (an object) -> a file; ``s3://b/prefix/`` -> a directory; a glob over
    object names (``s3://b/prefix/ML10_train_*.npz``) -> the local glob over the matching objects' copies."""
    if not uri.startswith("s3://"):
        return os.path.expanduser(uri)
    prefix, _, name = uri.rpartition("/")
    glob = any(c in name for c in "*?[")
    if glob or not name:                        # a prefix: sync every object (matching the glob) under it
        dst = os.path.join(cache_root(), prefix[5:])
        args = ["--exclude", "*", "--include", name] if glob else []
        subprocess.run(["aws", "s3", "sync", "--only-show-errors", *args, prefix + "/", dst], check=True)
        return os.path.join(dst, name) if glob else dst
    dst = os.path.join(cache_root(), uri[5:])
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = f"{dst}.part{os.getpid()}"
        subprocess.run(["aws", "s3", "cp", "--only-show-errors", uri, tmp], check=True)
        shutil.move(tmp, dst)
    return dst
