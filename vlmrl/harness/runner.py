"""Worker subprocesses that run jobs through one function, in parallel, each job under a hard wall-clock timeout.

    pool = WorkerPool("vlmrl.harness.xap_metaworld:run_program", workers=16, timeout_s=120)
    results = pool.map(jobs)        # one dict per job, in order: {"ok": value} or {"error": ..., "message": ...}
    pool.close()

Each worker is a fresh interpreter (``python -m vlmrl.harness.runner <module:function>``), not a fork, so nothing of
the parent (CUDA contexts, threads, a model in memory) is inherited; the parent's import path is passed on. A worker
runs one job at a time on its main thread, so signal-based deadlines inside a job work (``x_harness`` interrupts an
overrunning program call with SIGALRM). What can go wrong with a job, and what ``map`` returns for it:

* the function raised: ``{"error": "exception", "type", "message": traceback}``; the worker carries on;
* the job ran past ``timeout_s``: the worker is killed (SIGKILL), ``{"error": "timeout"}``;
* the worker died (segfault, out of memory, killed): ``{"error": "crash", "message": exit status}``.

A killed or dead worker is replaced; the other jobs go on. A worker reports ready once it has imported its function;
one that dies or hangs before that raises ``WorkerStartError`` (a broken setup must not turn into failed jobs).
``mem_gb`` caps each worker's address space (``RLIMIT_AS``, Linux), so a program that allocates without bound gets a
MemoryError instead of taking the machine down.

Protocol: length-prefixed pickles on the worker's stdin and on a private copy of its stdout; the worker points fd 1 at
stderr, so nothing a job prints can corrupt the stream.
"""
from __future__ import annotations

import atexit
import importlib
import os
import pickle
import select
import struct
import subprocess
import sys
import time
import traceback
from collections import deque

_HEADER = struct.Struct("<Q")
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def _write(fd: int, obj) -> None:
    data = pickle.dumps(obj, protocol=4)
    view = memoryview(_HEADER.pack(len(data)) + data)
    while view:
        n = os.write(fd, view)
        view = view[n:]


def _read_exact(fd: int, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            raise EOFError("worker stream closed")
        buf += chunk
    return bytes(buf)


def _read(fd: int):
    (n,) = _HEADER.unpack(_read_exact(fd, _HEADER.size))
    return pickle.loads(_read_exact(fd, n))


def resolve(path: str):
    """``"module:attribute"`` -> the attribute."""
    mod, _, name = path.partition(":")
    return getattr(importlib.import_module(mod), name)


class _Worker:
    def __init__(self, fn: str, env: dict):
        self.proc = subprocess.Popen([sys.executable, "-m", "vlmrl.harness.runner", fn], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, env=env, close_fds=True)
        self.out = self.proc.stdout.fileno()
        self.ready = False                       # True once the worker has imported its function
        self.job: int | None = None
        self.t0 = time.monotonic()

    def send(self, i: int, job) -> None:
        _write(self.proc.stdin.fileno(), job)
        self.job, self.t0 = i, time.monotonic()

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        for f in (self.proc.stdin, self.proc.stdout):
            try:
                f.close()
            except OSError:
                pass


class WorkerStartError(RuntimeError):
    """A worker died or hung before it was ready: the setup is broken (never a job's fault)."""


class WorkerPool:
    """``workers`` persistent worker processes running ``fn`` (``"module:function"``, a function of one picklable
    job). Workers start on the first ``map`` and are replaced when they die or are killed. A worker that cannot start
    (an import error, a bad environment) raises ``WorkerStartError`` instead of failing every job quietly."""

    def __init__(self, fn: str, workers: int = 8, timeout_s: float = 120.0, mem_gb: float = 0.0,
                 env: dict | None = None, start_timeout_s: float = 600.0):
        self.fn, self.n, self.timeout_s, self.start_timeout_s = fn, max(1, int(workers)), float(timeout_s), start_timeout_s
        self.env = dict(os.environ)
        self.env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p and os.path.isdir(p))
        for k in THREAD_VARS:                      # one thread per worker: the pool is the parallelism
            self.env.setdefault(k, "1")
        if mem_gb:
            self.env["VLMRL_WORKER_MEM_GB"] = str(mem_gb)
        self.env.update({k: str(v) for k, v in (env or {}).items()})
        self.workers: list[_Worker] = []
        self.restarts = 0
        atexit.register(self.close)

    def _spawn(self) -> _Worker:
        return _Worker(self.fn, self.env)

    def _replace(self, k: int) -> None:
        self.workers[k].kill()
        self.restarts += 1
        self.workers[k] = self._spawn()

    def map(self, jobs: list) -> list[dict]:
        results: list[dict | None] = [None] * len(jobs)
        todo = deque(range(len(jobs)))
        while len(self.workers) < min(self.n, len(jobs)):
            self.workers.append(self._spawn())
        while todo or any(w.job is not None for w in self.workers):
            for k, w in enumerate(self.workers):
                if w.ready and w.job is None and todo:
                    i = todo.popleft()
                    try:
                        w.send(i, jobs[i])
                    except (BrokenPipeError, OSError):        # died while idle: replace it, the job waits
                        todo.appendleft(i)
                        self._replace(k)
            watch = {w.out: k for k, w in enumerate(self.workers) if not w.ready or w.job is not None}
            ready, _, _ = select.select(list(watch), [], [], 0.2)
            for fd in ready:
                k = watch[fd]
                w = self.workers[k]
                try:
                    msg = _read(fd)
                except (EOFError, OSError, pickle.UnpicklingError) as exc:
                    code = w.proc.poll()
                    if not w.ready:
                        w.kill()
                        raise WorkerStartError(f"a {self.fn} worker died before it was ready (exit status {code}); "
                                               "its stderr has the reason") from exc
                    results[w.job] = {"error": "crash", "message": f"worker died (exit status {code}): {exc}"}
                    self._replace(k)
                    continue
                if not w.ready:
                    w.ready = True
                    continue
                results[w.job] = msg
                w.job = None
            now = time.monotonic()
            for k, w in enumerate(self.workers):
                if w.job is not None and now - w.t0 > self.timeout_s:
                    results[w.job] = {"error": "timeout", "message": f"no result within {self.timeout_s:g} s"}
                    self._replace(k)
                elif not w.ready and now - w.t0 > self.start_timeout_s:
                    w.kill()
                    raise WorkerStartError(f"a {self.fn} worker was not ready after {self.start_timeout_s:g} s")
        return results

    def close(self) -> None:
        for w in self.workers:
            try:
                w.proc.stdin.close()               # EOF: the worker returns
                w.proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired, ValueError):
                pass
            w.kill()
        self.workers = []


_SHARED: dict[tuple, list] = {}


def shared_pool(fn: str, workers: int, timeout_s: float, mem_gb: float = 0.0, env: dict | None = None) -> WorkerPool:
    """One pool per settings in this process, shared by every env that asks for it (the trainer's training env and
    its eval envs); ``release`` closes it when the last user is done."""
    key = (fn, int(workers), float(timeout_s), float(mem_gb), tuple(sorted((env or {}).items())))
    entry = _SHARED.get(key)
    if entry is None:
        entry = _SHARED[key] = [WorkerPool(fn, workers, timeout_s, mem_gb, env), 0]
    entry[1] += 1
    return entry[0]


def release(pool: WorkerPool) -> None:
    for key, entry in list(_SHARED.items()):
        if entry[0] is pool:
            entry[1] -= 1
            if entry[1] <= 0:
                pool.close()
                del _SHARED[key]
            return
    pool.close()


def _limit_memory() -> None:
    gb = float(os.environ.get("VLMRL_WORKER_MEM_GB") or 0)
    if gb > 0 and sys.platform.startswith("linux"):     # macOS does not enforce RLIMIT_AS (and refuses to set it)
        import resource
        cap = int(gb * 2**30)
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))


def _main(fn_path: str) -> None:
    out = os.dup(1)
    os.dup2(2, 1)                                  # anything a job prints goes to stderr
    _limit_memory()
    fn = resolve(fn_path)
    _write(out, {"ready": True})
    while True:
        try:
            job = _read(0)
        except EOFError:
            return
        try:
            res = {"ok": fn(job)}
        except BaseException as exc:  # noqa: BLE001  (reported to the parent; the worker serves the next job)
            res = {"error": "exception", "type": type(exc).__name__, "message": traceback.format_exc()[-6000:]}
        try:
            _write(out, res)
        except Exception as exc:  # noqa: BLE001  (e.g. an unpicklable result)
            _write(out, {"error": "exception", "type": type(exc).__name__, "message": f"result not sent: {exc}"})


if __name__ == "__main__":
    _main(sys.argv[1])
