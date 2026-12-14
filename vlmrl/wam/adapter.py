"""A trained WAM behind ``vlmrl.envs.world_model.WorldActionModel`` (batched ``init`` / ``step`` / ``render``), plus its
policy (``predict_action``) and ``observe`` (advance a state with a *real* observation instead of an imagined one).

    wam = MetaWorldWAM("runs/wam/ml10/wam.pt")
    env = WorldModelVecEnv(wam, carry_keys=("env_name",), extra_keys=metaworld_wam.OBS_KEYS)   # as env=metaworld_wam
    obs = env.reset(data.start_states(rows))               # offline: recorded frames (``EpisodeData.start_states``)
    obs = env.reset(start_states_from_env(real_env, sampler.sample(8, rng)))   # online: live resets of the real env

With the trainer: ``env=metaworld_wam`` with ``env_kwargs.wam="vlmrl.wam.adapter:make_wam"`` and
``env_kwargs.wam_kwargs={checkpoint: ...}`` (``make_wam`` checks the Metaworld config against the checkpoint);
offline starts with ``dataset_loader="vlmrl.wam.data:offline_records"``.

A start state needs ``image`` (the 224 crop), ``state`` (hand xyz cm + gripper opening), ``env_name`` (or
``instruction``) and ``object_offset``; ``goal_offset`` is optional (carried, dead-reckoned from the hand's motion, and
fed to the model only if it was trained with ``goal=True``). One frame is enough: the history is padded with it, as in
training. ``step`` returns 224x224 uint8 frames and extras ``success_prob`` (the success head: probability that the move
succeeded), ``success`` (``success_prob >= 0.5``, a bool: ``WorldModelVecEnv`` reads it with ``bool()``), ``done`` (the
probability; ``WorldModelVecEnv`` thresholds it at ``done_threshold``),
``state`` (hand xyz cm + gripper), ``object_offset``, ``goal_offset`` and ``moved`` (cm, camera frame), the fields
``MetaWorldTextInterface`` reads. Moves are the env's: (dx, dy, dz) cm in the camera frame, grip < 0 close / > 0 open /
0 keep, xyz shortened to 10 cm.
"""
from __future__ import annotations

import os
from typing import Any, Sequence

import numpy as np
import torch

from vlmrl.types import Obs
from vlmrl.wam.data import clip_move
from vlmrl.wam.model import VAE, VAEConfig, WAMConfig, WAMDiT, alpha_bars, sample
from vlmrl.wam.train import PAD_ACTION, state_vector


def start_states_from_env(env, start_states: Sequence[dict]) -> list[dict]:
    """Reset the real ``MetaWorldVecEnv`` (``action_frame="camera"``) to these start states and return them with the
    first observation attached (``image``, ``state``, ``object_offset``, ``goal_offset``, ``instruction``)."""
    from vlmrl.envs.metaworld import task_text
    obs = env.reset(start_states)
    return [dict(s, **obs_fields(o), instruction=task_text(s["env_name"])) for s, o in zip(start_states, obs)]


def obs_fields(o: Obs) -> dict:
    ex = o.extras or {}
    g = ex.get("goal_offset")
    return {"image": o.image, "state": np.asarray(o.state, np.float32)[:4],
            "object_offset": np.asarray(ex.get("object_offset"), np.float32),
            "goal_offset": None if g is None else np.asarray(g, np.float32)}


def wam_obs(frame, ex: dict, start: dict) -> Obs:
    """``WorldModelVecEnv(obs_fn=wam_obs)``: an ``Obs`` shaped like ``MetaWorldVecEnv``'s (state = hand + gripper;
    extras = object / goal offset, last move, reference action), from the WAM's extras or, at reset, from the start
    state. Not needed with ``WorldModelVecEnv(extra_keys=metaworld_wam.OBS_KEYS)``, which copies the same fields."""
    src = {**start, **ex}                       # the WAM's extras override the start state's fields
    g = src.get("goal_offset")
    extras = {"env_name": start.get("env_name"), "object_offset": src.get("object_offset"),
              "goal_offset": None if g is None or not np.isfinite(np.asarray(g, float)).all() else g,
              "moved": ex.get("moved"), "success_prob": float(ex.get("success_prob", 0.0))}
    if "ref_action" in ex:
        extras["ref_action"] = ex["ref_action"]
    return Obs(image=frame, state=np.asarray(src["state"], np.float32), extras=extras)


def make_wam(cfg=None, checkpoint: str = "", device: str | None = None, sample_steps: int = 20, policy_steps: int = 10,
             seed: int = 0, batch: int = 256, refresh_steps: int = 2000, refresh_lr: float = 5e-5,
             replay: str = "") -> "MetaWorldWAM":
    """Factory for ``env=metaworld_wam`` (``wam="vlmrl.wam.adapter:make_wam"``, ``wam_kwargs={checkpoint: ...}``; a
    local path or an ``s3://`` URI, fetched once).
    ``cfg``: the run's ``MetaWorldConfig``; the WAM was trained in the camera action frame on the 224 centre crop of the
    corner camera, so a config that differs is rejected rather than silently imagined in the wrong space."""
    assert checkpoint, "make_wam needs wam_kwargs.checkpoint"
    from vlmrl.remote import local_copy
    wam = MetaWorldWAM(local_copy(checkpoint), device=device, sample_steps=sample_steps, policy_steps=policy_steps, seed=seed,
                       max_delta=getattr(cfg, "max_delta", 10.0), batch=batch)
    wam.refresh_steps, wam.refresh_lr = refresh_steps, refresh_lr
    if replay:                                     # expert shards mixed into every refresh (keeps the original dynamics)
        import glob
        wam.replay = [p for g in replay.split(",") for p in sorted(glob.glob(local_copy(g.strip())))]
    if cfg is not None:
        size = wam.vae.cfg.image_size
        bad = {k: (getattr(cfg, k), want) for k, want in (("action_frame", "camera"), ("camera", "corner"),
                                                         ("crop", "center"), ("image_size", size))
               if getattr(cfg, k, want) != want}
        assert not bad, f"the WAM checkpoint needs these Metaworld settings (have, need): {bad}"
        unknown = set(getattr(cfg, "train_tasks", None) or []) - {t.removesuffix("-v3") for t in wam.tasks} - set(wam.tasks)
        if unknown:
            print(f"make_wam: tasks the WAM was not trained on: {sorted(unknown)}", flush=True)
    return wam


class MetaWorldWAM:
    """Batched WAM over a checkpoint from ``vlmrl.wam.train``. A model state is a dict per episode (latent history,
    previous moves, low-dim state, instruction embedding, last frame, ...)."""

    def __init__(self, checkpoint: str | dict, device: str | None = None, sample_steps: int = 20,
                 policy_steps: int = 20, seed: int = 0, env=None, max_delta: float = 10.0, batch: int = 256):
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False) if isinstance(checkpoint, str) else checkpoint
        self._ck = ck                                  # kept for update(): fine-tuning starts from the current weights
        self.refresh_steps, self.refresh_lr, self.replay, self._real = 2000, 5e-5, [], []
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.cfg = WAMConfig(**ck["model_cfg"])
        self.model = WAMDiT(self.cfg).to(self.dev).eval().requires_grad_(False)
        self.model.load_state_dict(ck["model"])
        self.vae = VAE(VAEConfig(**ck["vae_cfg"])).to(self.dev).eval().requires_grad_(False)
        self.vae.load_state_dict(ck["vae_state"])
        st = ck["stats"]
        T = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=self.dev)
        self.z_mean, self.z_std = float(st["latent_mean"]), float(st["latent_std"])
        self.s_mean, self.s_std, self.a_mean, self.a_std = (T(st[k]) for k in ("state_mean", "state_std", "action_mean", "action_std"))
        self.text_table = ck["text_table"]
        self.text_model = ck.get("train_cfg", {}).get("text_model")
        self.goal = bool(ck.get("train_cfg", {}).get("goal", False))
        self.R = np.asarray(ck["frame"], np.float64)             # columns: action-frame axes in world coordinates
        self.tasks = list(ck.get("tasks", []))
        self.ab = alpha_bars(self.cfg, self.dev)
        self.sample_steps, self.policy_steps, self.max_delta, self.bs = sample_steps, policy_steps, max_delta, batch
        self.env = env
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)

    # ------------------------------------------------------------------ helpers
    def _text(self, st: dict) -> np.ndarray:
        from vlmrl.envs.metaworld import task_text
        t = st.get("instruction") or task_text(st["env_name"])
        if t not in self.text_table:                          # a new instruction: embed it with the training encoder
            from vlmrl.wam.text import embed_texts
            self.text_table[t] = embed_texts([t], self.text_model)[0]
        return np.asarray(self.text_table[t], np.float32)

    @torch.no_grad()
    def encode(self, images: Sequence[np.ndarray]) -> torch.Tensor:
        """uint8 frames -> normalized latents [N, C, h, w]."""
        out = []
        for i in range(0, len(images), self.bs):
            x = torch.from_numpy(np.stack(images[i:i + self.bs])).to(self.dev).permute(0, 3, 1, 2).float() / 255
            out.append((self.vae.encode(x)[0] - self.z_mean) / self.z_std)
        return torch.cat(out)

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> list[np.ndarray]:
        out = []
        for i in range(0, len(z), self.bs):
            x = self.vae.decode(z[i:i + self.bs] * self.z_std + self.z_mean).clamp(0, 1)
            out += list((x.permute(0, 2, 3, 1) * 255).round().byte().cpu().numpy())
        return out

    def _frame_vec(self, v_world):
        return self.R.T @ np.asarray(v_world, np.float64)

    def env_action(self, a) -> np.ndarray:
        """A move as the env executes it: xyz shortened to ``max_delta``, grip -1 / 0 / +1."""
        a = clip_move(np.asarray(a, np.float32).reshape(-1)[:4], self.max_delta)
        a[3] = 0.0 if abs(a[3]) <= 1e-3 else np.sign(a[3])
        return a

    def _sv(self, state, obj, goal):
        return state_vector(state, obj, goal, self.goal)

    # ------------------------------------------------------------------ protocol
    def init(self, start_states: Sequence[dict[str, Any]]) -> list[dict]:
        starts = list(start_states)
        missing = [i for i, s in enumerate(starts) if s.get("image") is None]
        if missing:
            assert self.env is not None, "start states without an image need MetaWorldWAM(env=MetaWorldVecEnv(...))"
            filled = start_states_from_env(self.env, [starts[i] for i in missing])
            for i, f in zip(missing, filled):
                starts[i] = f
        z = self.encode([np.asarray(s["image"], np.uint8) for s in starts])
        out = []
        for s, zi in zip(starts, z):
            hand = np.asarray(s["state"], np.float32)[:3]
            g = s.get("goal_offset")
            g = None if g is None or not np.isfinite(np.asarray(g, float)).all() else np.asarray(g, np.float64)
            obj = s.get("object_offset")
            obj = np.zeros(3, np.float32) if obj is None else np.asarray(obj, np.float32)
            out.append({"z": zi[None].repeat(self.cfg.history, 1, 1, 1), "past": np.tile(PAD_ACTION, (self.cfg.n_past, 1)),
                        "state": self._sv(s["state"], obj, g), "text": self._text(s), "frame": np.asarray(s["image"], np.uint8),
                        "goal": None if g is None else g + self._frame_vec(hand), "env_name": s.get("env_name"),
                        "t": 0, "success": 0.0})
        return out

    def render(self, states: list[dict]) -> list[np.ndarray]:
        return [s["frame"] for s in states]

    def _batch(self, states):
        hist = torch.stack([s["z"] for s in states])
        past = (torch.as_tensor(np.stack([s["past"] for s in states]), dtype=torch.float32, device=self.dev) - self.a_mean) / self.a_std
        st = (torch.as_tensor(np.stack([s["state"] for s in states]), device=self.dev) - self.s_mean) / self.s_std
        text = torch.as_tensor(np.stack([s["text"] for s in states]), device=self.dev)
        return hist, past, st, text

    def _goal_offset(self, s, hand):
        return None if s["goal"] is None else (s["goal"] - self._frame_vec(hand)).astype(np.float32)

    def _advance(self, s, z_next, a, state_raw, frame, success):
        hand0, hand1 = s["state"][:3], state_raw[:3]
        g = self._goal_offset(s, hand1)
        if self.goal and g is not None:
            state_raw = state_raw.copy()
            state_raw[7:10] = g
        return {**s, "z": torch.cat([s["z"][1:], z_next[None]]), "past": np.concatenate([s["past"][1:], a[None]]),
                "state": state_raw, "frame": frame, "t": s["t"] + 1, "success": success,
                "moved": self._frame_vec(hand1 - hand0).astype(np.float32), "goal_offset": g}

    @torch.no_grad()
    def step(self, states: list[dict], actions) -> tuple[list[dict], list[np.ndarray], dict[str, np.ndarray]]:
        acts = np.stack([self.env_action(a) for a in np.asarray(actions, np.float32).reshape(len(states), -1)])
        nxt, frames, succ, vals = [], [], [], []
        for i in range(0, len(states), self.bs):
            ss, aa = states[i:i + self.bs], acts[i:i + self.bs]
            hist, past, st, text = self._batch(ss)
            a = (torch.as_tensor(aa, device=self.dev) - self.a_mean) / self.a_std
            z, s, logit, _ = sample(self.model, self.ab, self.sample_steps, "world", text, hist, past, st, action=a,
                                    generator=self.gen)
            s_raw = (s * self.s_std + self.s_mean).cpu().numpy()
            s_raw[:, 3] = np.clip(s_raw[:, 3], 0.0, 1.0)
            logit = logit.float()
            if logit.dim() == 2:                 # value_head: [success, value] logits
                vals.append(torch.sigmoid(logit[:, 1]).cpu().numpy())
                logit = logit[:, 0]
            p = torch.sigmoid(logit).cpu().numpy()
            fr = self.decode(z)
            for j, x in enumerate(ss):
                nxt.append(self._advance(x, z[j], aa[j], s_raw[j], fr[j], float(p[j])))
            frames += fr
            succ.append(p)
        p = np.concatenate(succ)
        extras = {"success": p >= 0.5, "success_prob": p, "done": p, "state": np.stack([n["state"][:4] for n in nxt]),
                  "object_offset": np.stack([n["state"][4:7] for n in nxt]), "moved": np.stack([n["moved"] for n in nxt]),
                  "goal_offset": [n["goal_offset"] for n in nxt]}      # None where the start state had no goal
        if vals:                                   # value_head: predicted value of the next observation, in [0, 1]
            extras["value"] = np.concatenate(vals)
        return nxt, frames, extras

    @torch.no_grad()
    def predict_action(self, states: list[dict], steps: int | None = None) -> np.ndarray:
        """The WAM's policy at these states: (N, 4) moves in the env's action space (camera frame, cm; grip +1 open /
        -1 close), e.g. the reference action at imagined states, or a policy for the real env."""
        out = []
        for i in range(0, len(states), self.bs):
            hist, past, st, text = self._batch(states[i:i + self.bs])
            _, _, _, a = sample(self.model, self.ab, steps or self.policy_steps, "policy", text, hist, past, st,
                                generator=self.gen)
            out.append((a * self.a_std + self.a_mean).cpu().numpy())
        a = np.concatenate(out) if out else np.zeros((0, 4), np.float32)
        a = clip_move(a, self.max_delta)
        a[:, 3] = np.where(a[:, 3] >= 0, 1.0, -1.0)
        return a.astype(np.float32)

    @torch.no_grad()
    def goal_action(self, states: list[dict], targets, steps: int | None = None, unconditional: bool = True) -> np.ndarray:
        """Moves toward commanded targets, from a model trained with hindsight targets (``model.target_dim``):
        ``targets`` (N, 4) = where the hand should get (dx, dy, dz cm from the hand, camera frame) and the grip
        command on the way (+1 open, -1 close, 0 none). The model picks the move (how to approach, when to grip) the
        data took toward such targets; ``unconditional``: without the instruction (a task-agnostic motor prior)."""
        assert self.cfg.target_dim, "this checkpoint has no target input (train with model.target_dim and p_goal)"
        from vlmrl.wam.train import goal_target
        t = np.asarray(targets, np.float32).reshape(len(states), -1)
        tg = torch.as_tensor(goal_target(t[:, :3], np.sign(t[:, 3]) if t.shape[1] > 3 else 0.0), device=self.dev)
        out = []
        for i in range(0, len(states), self.bs):
            hist, past, st, text = self._batch(states[i:i + self.bs])
            if unconditional:
                text = torch.zeros_like(text)
            _, _, _, a = sample(self.model, self.ab, steps or self.policy_steps, "policy", text, hist, past, st,
                                generator=self.gen, target=tg[i:i + self.bs])
            out.append((a * self.a_std + self.a_mean).cpu().numpy())
        a = clip_move(np.concatenate(out), self.max_delta)
        a[:, 3] = np.where(np.abs(a[:, 3]) < 0.5, 0.0, np.sign(a[:, 3]))
        return a.astype(np.float32)

    def update(self, trajectories, workdir: str) -> dict:
        """Fine-tune on real episodes (``vlmrl.types.Trajectory`` from the real env, camera frame) collected so far,
        mixed with ``replay`` shards: every call adds this batch to the buffer, then runs ``refresh_steps`` of training
        from the current weights (``train.finetune``) and loads the result. ``workdir`` keeps the shards and the latest
        weights (``restore`` loads them on resume)."""
        import time

        from vlmrl.wam.data import episode_from_trajectory, save_episodes
        from vlmrl.wam.train import finetune
        eps = [e for e in (episode_from_trajectory(t) for t in trajectories) if len(e.steps["action"])]
        if not eps:
            return {"refresh_episodes": 0}
        t0 = time.time()
        os.makedirs(workdir, exist_ok=True)
        n = len(self._real)
        self._real.append(save_episodes(os.path.join(workdir, f"real_{n:03d}.npz"), eps, np.asarray(self.R, np.float32)))
        cur = os.path.join(workdir, "current.pt")
        w = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
        torch.save({**self._ck, "model": w, "raw": w}, cur)     # finetune starts its weights and EMA from these
        out = finetune(cur, self._real + list(self.replay), os.path.join(workdir, f"ft_{n:03d}"), steps=self.refresh_steps,
                       lr=self.refresh_lr, device=str(self.dev), eval_every=10 ** 9, val_frac=0.0)
        self._load(out)
        os.replace(out, os.path.join(workdir, "latest.pt"))
        return {"refresh_episodes": len(eps), "refresh_buffer": sum(1 for _ in self._real), "refresh_seconds": time.time() - t0}

    def restore(self, workdir: str) -> bool:
        """Load the latest refreshed weights and the real-episode buffer from ``workdir`` (a resumed run)."""
        import glob
        latest = os.path.join(workdir, "latest.pt")
        if not os.path.exists(latest):
            return False
        self._load(latest)
        self._real = sorted(glob.glob(os.path.join(workdir, "real_*.npz")))
        return True

    def _load(self, path: str):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ck["model"])
        self._ck = {**self._ck, "model": ck["model"], "raw": ck.get("raw", ck["model"])}

    @torch.no_grad()
    def observe(self, states: list[dict], actions, observations: Sequence[Obs | dict]) -> list[dict]:
        """Advance states with real observations (``Obs`` or ``obs_fields`` dicts) after the executed moves (closed-loop
        control with the real env, or teacher-forced evaluation)."""
        obs = [o if isinstance(o, dict) else obs_fields(o) for o in observations]
        z = self.encode([np.asarray(o["image"], np.uint8) for o in obs])
        out = []
        for s, a, o, zi in zip(states, actions, obs, z):
            sv = self._sv(o["state"], o["object_offset"], o.get("goal_offset"))
            out.append(self._advance(s, zi, self.env_action(a), sv, np.asarray(o["image"], np.uint8), 0.0))
        return out
