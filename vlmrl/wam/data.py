"""Episodes for the WAM: the on-disk format, a loader that also yields offline start states, and the collector.

On-disk format: one ``.npz`` shard holds many episodes. *Step arrays* have one row per observation (an episode of T
moves has T + 1 rows, in order); *episode arrays* (prefix ``ep_``) one row per episode. All moves and offsets are in
the env's camera-aligned action frame (``MetaWorldVecEnv(action_frame="camera")``: +dx right in the image, +dy away
from the camera, +dz up), lengths in cm.

=================  ====================  =====================================================================
key                shape / dtype          content
=================  ====================  =====================================================================
image              (N, 224, 224, 3) u8    the observation (the env's 224 crop of the corner camera)
state              (N, 4) f32             hand xyz (cm, Metaworld's world frame), gripper opening (``Obs.state``)
object_offset      (N, 3) f32             the task's first object minus the hand (``Obs.extras["object_offset"]``)
goal_offset        (N, 3) f32             the goal minus the hand (``Obs.extras["goal_offset"]``; NaN if none)
moved              (N, 3) f32             how far the hand moved in the move that led here (0 at t = 0)
action             (N, 4) f32             the move executed from this observation (NaN on an episode's last row)
expert_action      (N, 4) f32             the scripted expert's move here (``oracle_action``; raw, not clipped)
random             (N,) bool              the executed move was a random one (not the expert's + noise)
success            (N,) bool              this observation is a success (Metaworld ``info["success"]``)
path               (N,) i16               simulator steps so far (Metaworld truncates at 500)
progress           (N,) f32               Metaworld's dense reward at this observation (``mw_progress``)
episode, t         (N,) i32, (N,) i16     episode index (within the shard), turn index
ep_env_name        (E,) str               task class, e.g. ``push-v3`` (LIBERO: ``suite:task_id``)
ep_instruction     (E,) str               the instruction (empty: Metaworld's ``task_text(env_name)``)
ep_benchmark ...   (E,) str / int         ``ep_benchmark``, ``ep_split``, ``ep_bench_seed``, ``ep_task``, ``ep_seed``:
                                          the env start state, so an episode can be reset in the simulator
ep_noise           (E,) f32               std (cm) of the Gaussian noise added to the expert's moves (DART)
ep_random_p        (E,) f32               per-turn probability of a random move instead
ep_end             (E,) str               success | truncated | max_turns
ep_rand_vec        (E, 9) f32             the variation's object / goal positions (NaN-padded)
frame              (3, 3) f32             columns: the action frame's axes in world coordinates
=================  ====================  =====================================================================

``load_episodes(paths)`` concatenates shards (episode indices made global) into an ``EpisodeData``;
``EpisodeData.start_states(rows)`` turns rows into start states for ``MetaWorldWAM.init`` (offline RL from recorded
frames, with the expert's move as the reference action) that also reset the simulator (``benchmark``, ``split``,
``task``, ...). ``collect_episodes`` drives the scripted experts through ``MetaWorldVecEnv`` with DART noise and random
moves; ``episode_from_trajectory`` converts a ``vlmrl.types.Trajectory`` from the real env into an episode (to
fine-tune on new real transitions).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

STEP = {"image": np.uint8, "state": np.float32, "object_offset": np.float32, "goal_offset": np.float32,
        "moved": np.float32, "action": np.float32, "expert_action": np.float32, "random": bool, "success": bool,
        "path": np.int16, "progress": np.float32}
EP_STR = ("env_name", "benchmark", "split", "end", "instruction")
IMAGE_KEYS = ("image", "agentview", "wrist")      # frame arrays (``images=False`` skips them)
EP_NUM = {"bench_seed": np.int64, "task": np.int64, "seed": np.int64, "noise": np.float32, "random_p": np.float32}
RAND_VEC = 9


def clip_move(a: np.ndarray, max_delta: float = 10.0) -> np.ndarray:
    """The move the env executes: xyz shortened to ``max_delta`` cm (``MetaWorldVecEnv.step``); grip unchanged."""
    a = np.array(a, dtype=np.float32, copy=True)
    n = np.linalg.norm(a[..., :3], axis=-1, keepdims=True)
    a[..., :3] *= np.minimum(1.0, max_delta / np.maximum(n, 1e-8))
    return a


@dataclass
class Episode:
    """One episode, T moves: per-observation lists of length T + 1 (``action`` / ``random``: T)."""
    env_name: str
    meta: dict = field(default_factory=dict)       # benchmark, split, bench_seed, task, seed, noise, random_p, end
    steps: dict = field(default_factory=lambda: {k: [] for k in STEP})

    def add_obs(self, obs, expert_action=None, success=False):
        ex = obs.extras or {}
        g = ex.get("goal_offset")
        s = self.steps
        s["image"].append(np.asarray(obs.image, dtype=np.uint8))
        s["state"].append(np.asarray(obs.state, dtype=np.float32)[:4])
        s["object_offset"].append(np.asarray(ex.get("object_offset", [np.nan] * 3), dtype=np.float32))
        s["goal_offset"].append(np.asarray(g if g is not None else [np.nan] * 3, dtype=np.float32))
        s["moved"].append(np.asarray(ex.get("moved", np.zeros(3)), dtype=np.float32))
        s["expert_action"].append(np.asarray(expert_action if expert_action is not None else [np.nan] * 4, np.float32))
        s["success"].append(bool(success))
        s["path"].append(int(ex.get("path", 0)))
        s["progress"].append(float(ex.get("mw_progress", np.nan)))

    def add_action(self, a, random=False):
        self.steps["action"].append(np.asarray(a, dtype=np.float32)[:4])
        self.steps["random"].append(bool(random))

    def __len__(self):
        return len(self.steps["image"])


def save_episodes(path: str, episodes: Sequence[Episode], frame: np.ndarray | None = None) -> str:
    """Write episodes as one shard (see the module docstring)."""
    out: dict[str, np.ndarray] = {}
    for k, dt in STEP.items():
        rows = []
        for e in episodes:
            v = list(e.steps[k])
            if k in ("action", "random"):           # one fewer than observations: pad the last row
                v = v + [np.full(4, np.nan, np.float32) if k == "action" else False]
            rows.append(np.stack([np.asarray(x) for x in v]).astype(dt))
        out[k] = np.concatenate(rows) if rows else np.zeros((0,), dt)
    out["episode"] = np.concatenate([np.full(len(e), i, np.int32) for i, e in enumerate(episodes)])
    out["t"] = np.concatenate([np.arange(len(e), dtype=np.int16) for e in episodes])
    out["ep_env_name"] = np.array([e.env_name for e in episodes])
    for k in EP_STR[1:]:
        out[f"ep_{k}"] = np.array([str(e.meta.get(k, "")) for e in episodes])
    for k, dt in EP_NUM.items():
        out[f"ep_{k}"] = np.array([e.meta.get(k, -1 if dt is np.int64 else np.nan) for e in episodes], dtype=dt)
    rv = np.full((len(episodes), RAND_VEC), np.nan, np.float32)
    for i, e in enumerate(episodes):
        v = np.asarray(e.meta.get("rand_vec", []), dtype=np.float32)[:RAND_VEC]
        rv[i, :len(v)] = v
    out["ep_rand_vec"] = rv
    out["frame"] = np.asarray(frame if frame is not None else np.full((3, 3), np.nan), np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **out)
    os.replace(tmp, path)
    return path


class EpisodeData:
    """Shards concatenated: ``self.steps[key]`` (rows), ``self.eps[key]`` (episodes, without the ``ep_`` prefix)."""

    def __init__(self, steps: dict, eps: dict, frame: np.ndarray, paths: Sequence[str] = ()):
        self.steps, self.eps, self.frame, self.paths = steps, eps, frame, list(paths)
        ep = steps["episode"]
        self.ep_first = np.searchsorted(ep, np.arange(len(eps["env_name"])))
        self.ep_len = np.bincount(ep, minlength=len(eps["env_name"]))

    @classmethod
    def load(cls, paths: Sequence[str] | str, images: bool = True, latents: str | None = None,
             cameras: Sequence[str] | None = None) -> "EpisodeData":
        """``images=False`` skips the frames; ``latents`` (a tag) loads cached latents (``latent_path``) instead, one
        array per camera (``steps["latent_<cam>"]``) with ``cameras`` (native shards, ``vlmrl.wam.native``)."""
        paths = [paths] if isinstance(paths, str) else list(paths)
        steps, eps, frames, offset = {}, {}, [], 0
        ep_keys: dict[str, np.dtype] = {f"ep_{k}": np.dtype("<U1") for k in EP_STR}
        for p in paths:                                    # every shard's episode fields (some lack newer ones)
            with np.load(p, allow_pickle=False) as d:
                for k in d.files:
                    if k.startswith("ep_") and k not in ep_keys:
                        ep_keys[k] = d[k].dtype
        for p in paths:
            with np.load(p, allow_pickle=False) as d:
                keys = [k for k in d.files if k not in IMAGE_KEYS or images]
                n_ep = len(d["ep_env_name"])
                for k in keys:
                    v = d[k]
                    if k == "frame":
                        frames.append(v)
                    elif k.startswith("ep_"):
                        eps.setdefault(k[3:], []).append(v)
                    else:
                        steps.setdefault(k, []).append(v + offset if k == "episode" else v)
                for k, dt in ep_keys.items():              # fields this shard lacks: "" / -1
                    if k not in d.files:
                        eps.setdefault(k[3:], []).append(np.full(n_ep, "" if dt.kind in "US" else -1, dtype=dt
                                                                 if dt.kind not in "US" else None))
            if latents and cameras:
                for cam in cameras:
                    steps.setdefault(f"latent_{cam}", []).append(np.load(latent_path(p, f"{latents}-{cam}")))
            elif latents:
                steps.setdefault("latent", []).append(np.load(latent_path(p, latents)))
            offset += n_ep
        steps = {k: np.concatenate(v) for k, v in steps.items()}
        eps = {k: np.concatenate(v) for k, v in eps.items()}
        good = [f for f in frames if np.isfinite(f).all()]
        frame = good[0] if good else np.eye(3, dtype=np.float32)
        assert all(np.allclose(f, frame, atol=1e-4) for f in good), "shards with different action frames"
        return cls(steps, eps, frame, paths)

    def __len__(self):
        return len(self.steps["episode"])

    @property
    def n_episodes(self) -> int:
        return len(self.eps["env_name"])

    def row_env(self) -> np.ndarray:
        return self.eps["env_name"][self.steps["episode"]]

    def instruction(self, e: int) -> str:
        """Episode ``e``'s instruction: the recorded one, else Metaworld's text for its task."""
        t = str(self.eps["instruction"][e]) if "instruction" in self.eps else ""
        if t:
            return t
        from vlmrl.envs.metaworld import task_text
        return task_text(str(self.eps["env_name"][e]))

    def select(self, tasks: Sequence[str] | None) -> "EpisodeData":
        """Only the episodes of these task classes (Metaworld names with or without ``-v3``; ``suite:id`` as is)."""
        if not tasks:
            return self
        want = {t if t.endswith("-v3") or ":" in t else f"{t}-v3" for t in tasks}
        keep_ep = np.isin(self.eps["env_name"], sorted(want))
        keep = keep_ep[self.steps["episode"]]
        new_id = np.cumsum(keep_ep) - 1
        steps = {k: v[keep] for k, v in self.steps.items()}
        steps["episode"] = new_id[steps["episode"]].astype(np.int32)
        return EpisodeData(steps, {k: v[keep_ep] for k, v in self.eps.items()}, self.frame, self.paths)

    def start_states(self, rows: Sequence[int] | None = None) -> list[dict]:
        """Rows (default: every episode's first observation) as start states for ``MetaWorldWAM.init``: the recorded
        frame, state, offsets and the expert's move (the reference action), plus the env start state (``benchmark``,
        ``split``, ``env_name``, ``task``, ``bench_seed``, ``seed``) of the episode they come from."""
        rows = self.ep_first if rows is None else np.asarray(rows)
        out = []
        for i in rows:
            e = int(self.steps["episode"][i])
            name = str(self.eps["env_name"][e])
            g = self.steps["goal_offset"][i]
            st = {"env_name": name, "instruction": self.instruction(e), "state": self.steps["state"][i].copy(),
                  "object_offset": self.steps["object_offset"][i].copy(),
                  "goal_offset": g.copy() if np.isfinite(g).all() else None,
                  "expert_action": self.steps["expert_action"][i].copy(),
                  "ref_action": self.steps["expert_action"][i].copy(),     # the name the action_align reward reads
                  "episode": e, "t": int(self.steps["t"][i]),
                  "benchmark": str(self.eps["benchmark"][e]), "split": str(self.eps["split"][e]),
                  "task": int(self.eps["task"][e]), "bench_seed": int(self.eps["bench_seed"][e]),
                  "seed": int(self.eps["seed"][e])}
            if "image" in self.steps:
                st["image"] = self.steps["image"][i]
            out.append(st)
        return out


def load_episodes(paths, images: bool = True, latents: str | None = None) -> EpisodeData:
    return EpisodeData.load(paths, images=images, latents=latents)


def offline_records(paths: str | Sequence[str], tasks: str | Sequence[str] | None = None, rows: str = "all",
                    split: str | None = None, max_records: int | None = None, seed: int = 0) -> list[dict]:
    """``dataset_loader`` for ``env=metaworld_wam start=offline``: recorded observations as start-state records
    (``image``, ``state``, ``env_name``, ``instruction``, ``object_offset``, ``goal_offset``, ``ref_action`` = the
    recorded expert move, ``split``), via ``EpisodeData.start_states``.

    ``paths``: shards or globs (comma-separated in one string is fine; ``s3://`` globs are fetched once). ``tasks``:
    only these classes (``ML10``, ``MT10``, task names; see ``resolve_tasks``). ``rows``: ``"all"`` = every
    observation with a move after it (not an episode's last), ``"first"`` = episode starts only. ``split``: the
    task-level split ``OfflineStartSampler`` filters on. By default it is the recorded one, except for the training
    pool (``ML1:<task>`` episodes), whose ML1 train / test variations are all training-task episodes: they get
    ``split="train"``, and their exact simulator start state moves to ``record["sim"]`` (so nothing resets a
    simulator to the wrong variation by mistake)."""
    import glob as _glob
    if isinstance(paths, str):
        from vlmrl.remote import local_copy
        paths = [p for g in paths.split(",") for p in sorted(_glob.glob(local_copy(g.strip())))]
    paths = list(paths)
    data = EpisodeData.load(paths, images=not max_records)        # max_records: frames of the chosen rows only
    if tasks:
        data = data.select(resolve_tasks(tasks) if isinstance(tasks, str) else list(tasks))
    if rows == "first":
        idx = data.ep_first
    else:
        assert rows == "all", rows
        ep = data.steps["episode"]
        idx = np.nonzero(np.r_[ep[1:] == ep[:-1], False])[0]
    if max_records and len(idx) > max_records:
        idx = np.sort(np.random.default_rng(seed).choice(idx, max_records, replace=False))
    if max_records:
        data.steps["image"] = _rows_images(data, paths, idx)
    out = []
    for r in data.start_states(idx):
        if split is not None or r["benchmark"].startswith("ML1:"):
            r["sim"] = {k: r.pop(k) for k in ("benchmark", "split", "task", "bench_seed", "seed")}
            r["sim"]["env_name"] = r["env_name"]
            r["split"] = split or "train"
        out.append(r)
    return out


def _rows_images(data: EpisodeData, paths: Sequence[str], idx: np.ndarray) -> dict:
    """The frames of rows ``idx`` of ``data`` (loaded with ``images=False``), read shard by shard: {row: frame}, which
    ``start_states`` indexes like the full image array."""
    sizes, want = [], {}
    for p in paths:
        with np.load(p, allow_pickle=False) as d:
            sizes.append((p, len(d["episode"]), d["ep_env_name"]))
    names = set(map(str, data.eps["env_name"]))
    # rows of ``data`` follow the shards in order, minus the episodes ``select`` dropped: map back by (shard, row)
    keep, base = [], 0
    for p, n, env_names in sizes:
        with np.load(p, allow_pickle=False) as d:
            ep = d["episode"]
            ok = np.isin(np.asarray(env_names)[ep], sorted(names))
        keep.append((p, base, np.nonzero(ok)[0]))
        base += int(ok.sum())
    chosen = set(int(i) for i in idx)
    for p, start, local in keep:
        rows = [j for j in range(len(local)) if start + j in chosen]
        if rows:
            with np.load(p, allow_pickle=False) as d:
                img = d["image"]
                for j in rows:
                    want[start + j] = img[local[j]]
    return want


def latent_path(shard: str, tag: str) -> str:
    return f"{shard[:-4] if shard.endswith('.npz') else shard}.latents-{tag}.npy"


def episode_from_trajectory(tr, expert_actions: Sequence | None = None) -> Episode:
    """A ``vlmrl.types.Trajectory`` rolled out in the real ``MetaWorldVecEnv`` (camera frame) as an ``Episode``, e.g. to
    fine-tune the WAM on the VLM's own transitions. Turns without a valid action (``action=None``) end the episode;
    ``expert_actions`` (one per observation) are optional (NaN: the policy loss skips them)."""
    s = tr.start_state
    ep = Episode(env_name=s["env_name"], meta={k: s.get(k, "") for k in ("benchmark", "split")})
    ep.meta.update({k: s.get(k, -1) for k in ("bench_seed", "task", "seed")})
    ex = list(expert_actions) if expert_actions is not None else []
    turns = [t for t in tr.turns]
    if not turns:
        return ep
    ep.add_obs(turns[0].obs, ex[0] if ex else None)
    for j, t in enumerate(turns):
        if t.action is None:
            break
        ep.add_action(t.action)
        ep.add_obs(t.result.obs, ex[j + 1] if len(ex) > j + 1 else None, bool(t.result.info.get("success", False)))
    ep.meta["end"] = tr.end_reason
    return ep


# ----------------------------------------------------------------------------- collection (needs metaworld)

def resolve_tasks(spec: str) -> list[str]:
    """``MT10``, ``ML10`` (its training tasks), ``ML10-test``, ``ML45``, ``ML45-test`` or task names, comma-separated;
    LIBERO tasks as ``suite:id`` or ``suite:a-b``."""
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        b, _, split = part.partition("-")
        if ":" in part:
            suite, _, ids = part.partition(":")
            lo, _, hi = ids.partition("-")
            out += [f"{suite}:{i}" for i in range(int(lo), int(hi or lo) + 1)]
        elif b in ("MT10", "ML10", "ML45") and split in ("", "train", "test"):
            from vlmrl.envs.metaworld import benchmark, split_tasks
            out += sorted(split_tasks(benchmark(b), split or "train"))
        elif part:
            out.append(part if part.endswith("-v3") else f"{part}-v3")
    return list(dict.fromkeys(out))


@dataclass
class NoiseMix:
    """Per episode: with p_clean the expert + noise of std U(0, clean_max); with p_dart + std U(clean_max, dart_max);
    otherwise exploratory: + std U(0, explore_noise) and, each turn with probability U(*random_p), a random move
    (uniform direction, length U(0, max_delta), the expert's grip half the time, else open / keep / close)."""
    p_clean: float = 0.35
    p_dart: float = 0.35
    clean_max: float = 1.0
    dart_max: float = 3.0
    explore_noise: float = 2.0
    random_p: tuple = (0.2, 0.6)
    p_play: float = 0.0           # episodes of task-agnostic play instead (``PlayPolicy``): carry / push / poke the object

    def draw(self, rng) -> tuple[float, float]:
        u = rng.random()
        if u < self.p_clean:
            return float(rng.uniform(0, self.clean_max)), 0.0
        if u < self.p_clean + self.p_dart:
            return float(rng.uniform(self.clean_max, self.dart_max)), 0.0
        return float(rng.uniform(0, self.explore_noise)), float(rng.uniform(*self.random_p))


class PlayPolicy:
    """Task-agnostic play with the task's object (no per-task code): one plan per episode, drawn at random,
    * ``carry``: open, go above the object, descend, close, lift, carry it to a random point, open;
    * ``push``: go to the object's far side for a random horizontal direction, then push through it;
    * ``poke``: go to the object, then small random moves around it with random grip.
    Moves are offsets from the hand in the action frame (cm), from the observation's ``object_offset``; noise is added
    so the data covers near misses. Interaction data for the world model: what objects do when handled, whatever the
    task wants."""

    def __init__(self, rng, max_delta: float = 10.0):
        self.rng, self.max_delta = rng, max_delta
        self.plan = str(rng.choice(["carry", "push", "poke"], p=[0.5, 0.3, 0.2]))
        self.phase, self.t = 0, 0
        d = rng.normal(size=2)
        self.dir = np.r_[d / max(np.linalg.norm(d), 1e-8), 0.0]
        self.goal = np.r_[rng.uniform(-15, 15, 2), rng.uniform(-3, 8)]   # carry: target offset from the grasp point
        self.anchor = None

    def _to(self, rel, grip=0.0, tol=1.5):
        rel = np.asarray(rel, float) + self.rng.normal(0, 0.7, 3)
        return np.r_[rel, grip].astype(np.float32), float(np.linalg.norm(rel)) < tol

    def act(self, obs) -> np.ndarray:
        self.t += 1
        obj = np.asarray((obs.extras or {}).get("object_offset", [0, 0, 0]), float)
        if self.plan == "carry":
            if self.phase == 0:                                            # above the object, open
                a, done = self._to(obj + [0, 0, 6], 1.0, 2.5)
            elif self.phase == 1:                                          # down to it
                a, done = self._to(obj + [0, 0, 0.5], 1.0, 1.5)
            elif self.phase == 2:                                          # close
                a, done = np.r_[0, 0, 0, -1.0].astype(np.float32), True
            elif self.phase == 3:                                          # lift
                a, done = np.r_[0, 0, 8, 0].astype(np.float32), True
                self.anchor = np.zeros(3)
            elif self.phase == 4:                                          # carry to a random point
                a, done = self._to(self.goal - self.anchor, 0.0, 2.0)
                self.anchor = self.anchor + clip_move(a, self.max_delta)[:3]
            elif self.phase == 5:                                          # release
                a, done = np.r_[0, 0, 0, 1.0].astype(np.float32), True
            else:                                                          # then wander
                a, done = random_move(self.rng, np.zeros(4), self.max_delta), False
        elif self.plan == "push":
            if self.phase == 0:                                            # behind the object, low
                a, done = self._to(obj - 6 * self.dir + [0, 0, 0.5], -1.0, 2.0)
            else:                                                          # through it
                a, done = self._to(obj + 12 * self.dir, -1.0, 2.0)
        else:                                                              # poke
            if self.phase == 0:
                a, done = self._to(obj + [0, 0, 2], 1.0, 2.5)
            else:
                d = self.rng.normal(size=3)
                a = np.r_[d / max(np.linalg.norm(d), 1e-8) * self.rng.uniform(0, 4), self.rng.choice([-1.0, 0.0, 1.0])]
                a, done = a.astype(np.float32), False
        if done:
            self.phase += 1
        return clip_move(a, self.max_delta)


def random_move(rng, expert: np.ndarray, max_delta: float = 10.0) -> np.ndarray:
    d = rng.normal(size=3)
    d *= rng.uniform(0, max_delta) / max(np.linalg.norm(d), 1e-8)
    grip = expert[3] if rng.random() < 0.5 else float(rng.choice([-1.0, 0.0, 1.0]))
    return np.r_[d, grip].astype(np.float32)


def variation_pool(env_name: str, seeds: Sequence[int], exclude: np.ndarray | None = None,
                   exclude_cm: float = 1.0) -> list[tuple[dict, np.ndarray]]:
    """Start states over the ``ML1:<env_name>`` train + test variations of these benchmark seeds (100 per seed), minus
    any within ``exclude_cm`` of an excluded variation (``exclude``: rand_vecs, e.g. the evaluation benchmarks')."""
    from vlmrl.envs.metaworld import _rand_vec, benchmark, split_tasks
    bench = f"ML1:{env_name}"
    out = []
    for s in seeds:
        b = benchmark(bench, int(s))
        for split in ("train", "test"):
            for i, t in enumerate(split_tasks(b, split)[env_name]):
                v = _rand_vec(t)
                if exclude is not None and len(exclude):
                    if np.min(np.linalg.norm(exclude[:, :len(v)] - v[None], axis=1)) * 100.0 < exclude_cm:
                        continue
                out.append(({"benchmark": bench, "split": split, "env_name": env_name, "task": i,
                             "bench_seed": int(s), "seed": 0}, v))
    return out


def benchmark_variations(bench_name: str, split: str, tasks: Sequence[str] | None = None, seed: int = 0
                         ) -> list[tuple[dict, np.ndarray]]:
    """Every variation of a benchmark split as (start state, rand_vec): the evaluation sets."""
    from vlmrl.envs.metaworld import _rand_vec, benchmark, split_tasks
    out = []
    for name, vs in sorted(split_tasks(benchmark(bench_name, seed), split).items()):
        if tasks and name not in tasks:
            continue
        for i, t in enumerate(vs):
            out.append(({"benchmark": bench_name, "split": split, "env_name": name, "task": i, "bench_seed": seed,
                         "seed": 0}, _rand_vec(t)))
    return out


def collect_episodes(bench_name: str, starts: Sequence[tuple[dict, np.ndarray]], rng: np.random.Generator,
                     mix: NoiseMix | None = None, max_turns: int = 15, batch: int = 16, image_size: int = 224,
                     **env_kw) -> tuple[list[Episode], np.ndarray]:
    """Run one episode per start state: the scripted expert (``oracle_action``) with DART noise / random moves
    (``mix``), through ``MetaWorldVecEnv(action_frame="camera")``. The expert's move is recorded at every observation
    (including the last), the executed move at every turn. Returns the episodes and the action frame."""
    from vlmrl.envs.metaworld import MetaWorldVecEnv, oracle_action
    mix = mix or NoiseMix()
    env = MetaWorldVecEnv(bench_name, image_size=image_size, action_frame="camera", **env_kw)
    episodes, frame = [], None
    try:
        for b0 in range(0, len(starts), batch):
            chunk = list(starts[b0:b0 + batch])
            obs = env.reset([s for s, _ in chunk])
            frame = env.frame(0)
            eps, noise, rand_p, play = [], [], [], []
            for k, ((s, v), o) in enumerate(zip(chunk, obs)):
                sig, rp = mix.draw(rng)
                pl = PlayPolicy(rng) if rng.random() < mix.p_play else None
                if pl is not None:                 # play: no expert labels for the policy head
                    # (random_p = 1, noise = -1 mark play episodes in the shard)
                    sig, rp = -1.0, 1.0
                play.append(pl)
                ep = Episode(env_name=s["env_name"], meta={**{x: s.get(x) for x in ("benchmark", "split", "task", "seed")},
                                                         "bench_seed": s.get("bench_seed", 0), "noise": sig,
                                                         "random_p": rp, "rand_vec": v})
                ep.add_obs(o, oracle_action(env, k))
                eps.append(ep)
                noise.append(sig)
                rand_p.append(rp)
            active = list(range(len(chunk)))
            for t in range(max_turns):
                if not active:
                    break
                acts = []
                for k in active:
                    lab = eps[k].steps["expert_action"][-1]
                    if play[k] is not None:
                        a = play[k].act(obs[k])
                        eps[k].add_action(a, True)
                        acts.append(a)
                        continue
                    if rng.random() < rand_p[k]:
                        a, rnd = random_move(rng, lab), True
                    else:
                        a, rnd = np.r_[lab[:3] + rng.normal(0, noise[k], 3), lab[3]].astype(np.float32), False
                    eps[k].add_action(a, rnd)
                    acts.append(a)
                results = env.step(active, acts)
                still = []
                for k, r in zip(active, results):
                    obs[k] = r.obs
                    eps[k].add_obs(r.obs, oracle_action(env, k), bool(r.info.get("success")))
                    if r.terminated or r.truncated:
                        eps[k].meta["end"] = "success" if r.info.get("success") else "truncated"
                    elif t == max_turns - 1:
                        eps[k].meta["end"] = "max_turns"
                    else:
                        still.append(k)
                active = still
            episodes += eps
    finally:
        env.close()
    return episodes, frame
