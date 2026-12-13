"""Environments and world-action models served by another process (e.g. one running in a simulator's or a WAM's own
Python environment, on its own GPU), over plain HTTP.

* ``RemoteWAM(url)``: a ``vlmrl.envs.world_model.WorldActionModel`` whose states live on the server (the client holds
  ids); wrap it in ``WorldModelVecEnv`` like any WAM.
* ``RemoteVecEnv(url)``: a ``vlmrl.envs.base.VecEnv`` (reset from start states, step slots).
* ``serve(handlers, port)``: the server side: ``{"/path": fn(request) -> reply}``; one request at a time (the model
  behind it batches).

Messages are ``pack``-ed: a JSON skeleton with every numpy array moved into one ``.npz`` blob, so frames and latents
travel as binary and nothing is pickled. Routes: ``/wam/init`` ``{"start_states"}`` -> ``{"ids", "frames"}``,
``/wam/step`` ``{"ids", "actions"}`` -> ``{"ids", "frames", "extras"}``, ``/wam/predict_action`` ``{"ids"}`` ->
``{"actions"}``; ``/env/reset`` ``{"start_states"}`` -> ``{"obs"}``, ``/env/step`` ``{"ids", "actions"}`` ->
``{"results"}`` (``Obs`` / ``StepResult`` as dicts); ``/info`` -> anything.
"""
from __future__ import annotations

import io
import json
import struct
import urllib.request
from typing import Any, Callable, Sequence

import numpy as np

from vlmrl.types import Obs, StepResult


# ----------------------------------------------------------------------------- wire format
def pack(obj: Any) -> bytes:
    arrays: dict[str, np.ndarray] = {}

    def enc(x):
        if isinstance(x, np.ndarray):
            k = f"a{len(arrays)}"
            arrays[k] = x
            return {"__nd__": k}
        if isinstance(x, (np.floating, np.integer, np.bool_)):
            return x.item()
        if isinstance(x, dict):
            return {str(k): enc(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [enc(v) for v in x]
        return x

    head = json.dumps(enc(obj)).encode()
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return struct.pack("<I", len(head)) + head + buf.getvalue()


def unpack(data: bytes) -> Any:
    (n,) = struct.unpack("<I", data[:4])
    head = json.loads(data[4:4 + n])
    arrays = np.load(io.BytesIO(data[4 + n:]), allow_pickle=False)

    def dec(x):
        if isinstance(x, dict):
            return arrays[x["__nd__"]] if set(x) == {"__nd__"} else {k: dec(v) for k, v in x.items()}
        if isinstance(x, list):
            return [dec(v) for v in x]
        return x

    return dec(head)


def obs_to_dict(o: Obs) -> dict:
    return {"image": np.asarray(o.image), "state": None if o.state is None else np.asarray(o.state),
            "extras": dict(o.extras or {})}


def obs_from_dict(d: dict) -> Obs:
    return Obs(image=d["image"], state=d.get("state"), extras=d.get("extras") or {})


class Client:
    def __init__(self, url: str, timeout: float = 3600.0):
        self.url, self.timeout = url.rstrip("/"), timeout

    def call(self, path: str, msg: Any = None) -> Any:
        req = urllib.request.Request(self.url + path, data=pack(msg if msg is not None else {}), method="POST",
                                     headers={"Content-Type": "application/octet-stream"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return unpack(r.read())


# ----------------------------------------------------------------------------- clients
class RemoteWAM:
    """A world-action model on a server (``vlmrl.envs.world_model.WorldActionModel``). Model states are server-side
    ids; ``render`` returns the frames of the last ``init`` / ``step``."""

    def __init__(self, url: str, timeout: float = 3600.0, predict_action: bool = False):
        """``predict_action``: expose the server's action head (``WorldModelVecEnv`` then puts its reference action
        in every observation, for ``action_align``)."""
        self.client = Client(url, timeout)
        self._frames: dict[Any, np.ndarray] = {}
        if predict_action:
            self.predict_action = self._predict_action

    def init(self, start_states: Sequence[dict]) -> list:
        r = self.client.call("/wam/init", {"start_states": list(start_states)})
        self._frames.update(zip(r["ids"], r["frames"]))
        return list(r["ids"])

    def step(self, states: list, actions: np.ndarray):
        r = self.client.call("/wam/step", {"ids": list(states), "actions": np.asarray(actions)})
        self._frames.update(zip(r["ids"], r["frames"]))
        return list(r["ids"]), list(r["frames"]), r["extras"]

    def render(self, states: list) -> list[np.ndarray]:
        return [self._frames[s] for s in states]

    def _predict_action(self, states: list) -> np.ndarray:
        return np.asarray(self.client.call("/wam/predict_action", {"ids": list(states)})["actions"])


class RemoteVecEnv:
    """A ``VecEnv`` on a server: ``reset(start_states)`` creates the slots there, ``step(ids, actions)`` advances them.
    Each instance is its own ``session`` on the server; sessions of other ``group``s (other clients) coexist."""

    def __init__(self, url: str, timeout: float = 3600.0, group: str = "default"):
        import uuid
        self.client = Client(url, timeout)
        self.session, self.group = uuid.uuid4().hex, group

    def reset(self, start_states: Sequence[dict]) -> list[Obs]:
        r = self.client.call("/env/reset", {"start_states": list(start_states), "session": self.session,
                                            "group": self.group})
        return [obs_from_dict(o) for o in r["obs"]]

    def step(self, ids: Sequence[int], actions: Sequence[np.ndarray]) -> list[StepResult]:
        r = self.client.call("/env/step", {"ids": [int(i) for i in ids], "session": self.session,
                                           "actions": np.stack([np.asarray(a, np.float64) for a in actions])})
        return [StepResult(obs=obs_from_dict(x["obs"]), reward=float(x["reward"]), terminated=bool(x["terminated"]),
                           info=x.get("info") or {}) for x in r["results"]]

    def close(self):
        pass


# ----------------------------------------------------------------------------- server
def serve(handlers: dict[str, Callable[[Any], Any]], port: int, host: str = "0.0.0.0", threaded: bool = False):
    """Serve ``handlers`` until interrupted: one request at a time, or (``threaded``) each in its own thread (the
    handlers must then be safe to run concurrently)."""
    from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            fn = handlers.get(self.path)
            if fn is None:
                self.send_error(404, f"no route {self.path}")
                return
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            try:
                out = pack(fn(unpack(body)))
                code = 200
            except Exception as e:                       # report to the client instead of dropping the connection
                import traceback
                traceback.print_exc()
                out, code = json.dumps({"error": repr(e)}).encode(), 500
            self.send_response(code)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    print(f"[remote] serving {sorted(handlers)} on {host}:{port}", flush=True)
    (ThreadingHTTPServer if threaded else HTTPServer)((host, port), H).serve_forever()
