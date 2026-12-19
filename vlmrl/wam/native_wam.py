"""The native-chunk WAM (``WAMConfig.chunk > 1``, trained on ``vlmrl.wam.native`` traces) as the steered low-level
policy and as the imaginer of its own steered execution.

* ``NativeWAM``: batched policy chunks (``policy``: steered by a 3-D hand target, an agentview point, or unsteered)
  and world steps (``world``: a chunk -> the next frames, hand / fingers / goal objects, success, value) on per-episode
  states (``init`` from observations, ``observe`` with real ones, ``advance`` with imagined ones).
* ``NativeWAMRuntime``: the same model behind the interface ``vlmrl.flexpi.libero_sim.Mover`` and the simulator server
  use for Flex-π (``inputs_from_libero``, ``prompt``, ``chunks``, ``horizon``): methods ``wam`` (3-D target),
  ``wam2d`` (the target's agentview point) and ``wampolicy`` (unsteered) execute VLM moves as closed loops of steered
  chunks in the real simulator.
* ``imagine_moves``: the same closed loop in imagination: each chunk re-conditioned on the remaining displacement,
  the world mode supplying the next observation, until the predicted hand is within ``tol`` of the target (and the
  gripper commanded as asked) or ``max_chunks`` are done.

Positions are LIBERO's world frame: the hand and objects in cm, displacements in m where the Mover's API has them.
Grip: LIBERO's sign (+1 close, -1 open) on the outside; the model's target input uses +1 open (``goal_target``).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from vlmrl.wam.model import VAE, VAEConfig, WAMConfig, WAMDiT, alpha_bars, invert, sample
from vlmrl.wam.native import downsample, project_agentview, proprio
from vlmrl.wam.train import NATIVE_HAND, NATIVE_PAD, goal_target


def _project(cam: dict, points_world) -> np.ndarray:
    """``project_agentview`` from saved camera parameters (``camera_params``)."""
    c = (np.asarray(points_world, np.float64).reshape(-1, 3) - cam["pos"]) @ cam["mat"]
    z = np.maximum(-c[:, 2], 1e-6)
    return np.stack([0.5 + cam["f"] * c[:, 0] / z, 0.5 - cam["f"] * c[:, 1] / z], 1).astype(np.float32)


def camera_params(env) -> dict:
    """The agentview camera's pose and focal length (frame heights), for projecting targets later."""
    sim = env.env.sim
    cid = sim.model.camera_name2id("agentview")
    return {"pos": np.asarray(sim.data.cam_xpos[cid], np.float64).copy(),
            "mat": np.asarray(sim.data.cam_xmat[cid], np.float64).reshape(3, 3).copy(),
            "f": 0.5 / np.tan(np.deg2rad(float(sim.model.cam_fovy[cid])) / 2)}


def libero_inputs(obs: dict, env, names: Sequence[str | None], size: int = 128) -> dict:
    """What the WAM needs from a LIBERO observation (``OffScreenRenderEnv`` with agentview and wrist images): both
    frames upright at ``size``, the 14-D state (hand, axis-angle, fingers, goal object and target, cm) and the camera."""
    from vlmrl.flexpi.libero_sim import entity_pos
    hand, aa, fingers = proprio(obs)
    objs = np.full((2, 3), np.nan, np.float32)
    for i, n in enumerate(names):
        if n:
            try:
                objs[i] = np.asarray(entity_pos(env, n)) * 100.0
            except (KeyError, AttributeError):
                pass
    frames = [downsample(np.ascontiguousarray(obs[k][::-1]), size) for k in ("agentview_image", "robot0_eye_in_hand_image")]
    return {"frames": frames, "state": np.r_[hand, aa, fingers, objs.reshape(-1)].astype(np.float32),
            "cam": camera_params(env)}


class NativeWAM:
    """Batched chunk WAM over a checkpoint from ``train_wam(native=True)``. An episode state is a dict: ``z`` the
    latent history [K, M, C, h, w] (normalized; the last is the current observation), ``past`` the previous chunk
    [L, 7] (raw), ``state`` the 14-D state (raw), ``text``, ``frame`` (the current agentview, uint8), ``cam``."""

    def __init__(self, checkpoint: str | dict, device: str | None = None, sample_steps: int = 10, policy_steps: int = 10,
                 seed: int = 0, batch: int = 256, no_wrist: bool = False, guidance: float = 1.0,
                 q: float | None = None, q_guidance: float = 1.0, fixed_noise: bool = False):
        """``no_wrist``: the cameras after the first zeroed in the input (as in training's ``cam_dropout``), to measure
        what the wrist camera adds. ``guidance``: classifier-free guidance on the steering input (``model.sample``).
        ``q``: the advantage quantile the policy is asked for (``adv_input`` models; e.g. 1.0), with classifier-free
        ``q_guidance``. ``fixed_noise``: every policy sample starts from the same noise (the deterministic sampler then
        makes the chunk a function of its inputs: the executor in the simulator and in imagination draw the same
        chunk from the same observation)."""
        self.no_wrist, self.guidance, self.q, self.q_guidance = no_wrist, guidance, q, q_guidance
        self.fixed_noise, self.noise_seed, self._fixed = fixed_noise, seed, None
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False) if isinstance(checkpoint, str) else checkpoint
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.cfg = WAMConfig(**ck["model_cfg"])
        assert self.cfg.chunk > 1, "not a native-chunk checkpoint"
        self.model = WAMDiT(self.cfg).to(self.dev).eval().requires_grad_(False)
        self.model.load_state_dict(ck["model"])
        self.vae = VAE(VAEConfig(**ck["vae_cfg"])).to(self.dev).eval().requires_grad_(False)
        self.vae.load_state_dict(ck["vae_state"])
        st = ck["stats"]
        T = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=self.dev)
        self.z_mean, self.z_std = float(st["latent_mean"]), float(st["latent_std"])
        self.s_mean, self.s_std, self.a_mean, self.a_std = (T(st[k]) for k in ("state_mean", "state_std", "action_mean",
                                                                             "action_std"))
        self.text_table, self.text_model = ck["text_table"], ck.get("train_cfg", {}).get("text_model")
        self.ab = alpha_bars(self.cfg, self.dev)
        self.sample_steps, self.policy_steps, self.bs = sample_steps, policy_steps, batch
        self.size = self.vae.cfg.image_size
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        self.H = self.cfg.chunk

    # ------------------------------------------------------------------ encoding
    def text(self, instruction: str) -> np.ndarray:
        if instruction not in self.text_table:
            from vlmrl.wam.text import embed_texts
            self.text_table[instruction] = embed_texts([instruction], self.text_model)[0]
        return np.asarray(self.text_table[instruction], np.float32)

    @torch.no_grad()
    def encode(self, frames: Sequence[Sequence[np.ndarray]]) -> torch.Tensor:
        """Per observation, one uint8 frame per camera -> normalized latents [N, M, C, h, w] ([N, C, h, w], M = 1)."""
        M = self.cfg.cameras
        flat = [np.asarray(f[m], np.uint8) for f in frames for m in range(M)]
        out = []
        for i in range(0, len(flat), self.bs):
            x = torch.from_numpy(np.stack(flat[i:i + self.bs])).to(self.dev).permute(0, 3, 1, 2).float() / 255
            out.append((self.vae.encode(x)[0] - self.z_mean) / self.z_std)
        z = torch.cat(out)
        return z.view(len(frames), M, *z.shape[1:]) if M > 1 else z

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> list[np.ndarray]:
        """The agentview frames (uint8) of normalized latents [N, M, C, h, w] (or [N, C, h, w])."""
        z = z[:, 0] if self.cfg.cameras > 1 else z
        x = self.vae.decode(z * self.z_std + self.z_mean).clamp(0, 1)
        return list((x.permute(0, 2, 3, 1) * 255).round().byte().cpu().numpy())

    # ------------------------------------------------------------------ states
    def init(self, obs: Sequence[dict], instructions: Sequence[str]) -> list[dict]:
        """Episode states from observations (``libero_inputs`` dicts); the history is padded with the first frame and
        the previous chunk with still actions, its gripper the observation's ``grip`` (LIBERO's sign, +1 closed: the
        gripper as last commanded, e.g. mid-demonstration; default open). The gripper of the previous chunk is what
        ``imagine_moves`` holds during a move, as the real executor holds its current grip."""
        z = self.encode([o["frames"] for o in obs])
        K = self.cfg.history

        def past(o):
            p = np.tile(NATIVE_PAD, (self.H, 1))
            g = o.get("grip")
            if g is not None and np.isfinite(g) and g != 0:
                p[:, 6] = 1.0 if g > 0 else -1.0
            return p
        return [{"z": zi[None].repeat(K, *[1] * zi.dim()), "past": past(o),
                 "state": np.asarray(o["state"], np.float32), "text": self.text(t), "frame": np.asarray(o["frames"][0]),
                 "cam": o.get("cam"), "success": 0.0, "value": 0.0}
                for zi, o, t in zip(z, obs, instructions)]

    def _push(self, s: dict, z_next: torch.Tensor, chunk: np.ndarray, state_raw: np.ndarray, frame, success=0.0,
              value=0.0) -> dict:
        return {**s, "z": torch.cat([s["z"][1:], z_next[None]]), "past": np.asarray(chunk, np.float32),
                "state": np.asarray(state_raw, np.float32), "frame": frame, "success": float(success),
                "value": float(value)}

    def observe(self, states: list[dict], chunks, obs: Sequence[dict]) -> list[dict]:
        """Advance states with real observations after the executed chunks."""
        z = self.encode([o["frames"] for o in obs])
        return [self._push(s, zi, c, o["state"], np.asarray(o["frames"][0])) for s, zi, c, o in zip(states, chunks, obs, )]

    def _adv(self, B):
        """The advantage input: ``q`` in [0, 1], or ``q < 0`` the dropped token (q = 0, present = 0, as in
        training's ``adv_dropout``); None: no input at all."""
        if self.q is None or not self.cfg.adv_input:
            return {}
        tok = [self.q, 1.0] if self.q >= 0 else [0.0, 0.0]
        return {"adv": torch.tensor([tok] * B, device=self.dev), "adv_guidance": self.q_guidance}

    def _noise(self, B: int) -> dict:
        """``fixed_noise``: the policy's starting action and observation noise, the same for every row and call."""
        if not self.fixed_noise:
            return {}
        if self._fixed is None:
            c, g = self.cfg, torch.Generator(device=self.dev).manual_seed(self.noise_seed)
            cams = (c.cameras,) if c.cameras > 1 else ()
            rnd = lambda *shape: torch.randn(shape, device=self.dev, generator=g)
            self._fixed = (rnd(1, c.chunk, c.action_dim), rnd(1, *cams, c.latent_channels, c.latent_size, c.latent_size),
                           rnd(1, c.state_dim))
        a, z, s = (x.expand(B, *x.shape[1:]).clone() for x in self._fixed)
        return {"action_init": a, "obs_noise": (z, s)}

    def _batch(self, states):
        hist = torch.stack([s["z"] for s in states])
        if self.no_wrist and hist.dim() == 6:
            hist = hist.clone()
            hist[:, :, 1:] = 0.0
        past = (torch.as_tensor(np.stack([s["past"] for s in states]), device=self.dev) - self.a_mean) / self.a_std
        st = (torch.as_tensor(np.stack([s["state"] for s in states]), device=self.dev) - self.s_mean) / self.s_std
        st = torch.nan_to_num(st)
        text = torch.as_tensor(np.stack([s["text"] for s in states]), device=self.dev)
        return hist, past[:, None], st, text

    # ------------------------------------------------------------------ the two modes
    def targets(self, states, disp_cm=None, grip=None, mode: str = "3d"):
        """Steering inputs: ``disp_cm`` (N, 3) the remaining hand displacement (world, cm), ``grip`` (N,) LIBERO's
        sign (0: none); ``mode`` 3d / 2d (the target's agentview point, from each state's camera) / none."""
        N = len(states)
        if mode == "none" or disp_cm is None:
            return None, None
        g = -np.sign(np.asarray(grip if grip is not None else np.zeros(N), np.float32)).reshape(-1, 1)
        if mode == "3d":
            return torch.as_tensor(goal_target(np.asarray(disp_cm, np.float32), g), device=self.dev), None
        hand = np.stack([s["state"][NATIVE_HAND] for s in states]) / 100.0
        uv = np.stack([_project(s["cam"], h + d / 100.0)[0] for s, h, d in zip(states, hand, np.asarray(disp_cm))])
        t2 = np.concatenate([(uv - 0.5) * 2, g, np.ones_like(g)], 1).astype(np.float32)
        return None, torch.as_tensor(t2, device=self.dev)

    def _projector(self, disp_cm, grip, radius_cm: float | None, seg: int | None):
        """``x0_fn`` for ``sample``: the chunk's xyz projected (``vlmrl.flexpi.steer.project_env``, the OSC gain model)
        onto the remaining displacement ``disp_cm`` (N, 3), or with ``radius_cm`` onto the ball of that radius around
        it (trust: the chunk's own endpoint kept where it is inside), covered at a constant pace over ``steps_for`` its
        length, then holding still; ``grip`` (N,) LIBERO's sign sets the gripper (None: the model's)."""
        from vlmrl.flexpi.steer import GAIN, SPEED, Steer, project_env, steps_for, trust_target
        disp = np.asarray(disp_cm, np.float64) / 100.0
        n = steps_for(np.linalg.norm(disp, axis=1), SPEED, self.H)
        hold = torch.as_tensor(np.arange(self.H)[None] >= n[:, None], device=self.dev)
        g = None if grip is None else torch.as_tensor(np.asarray(grip, np.float32), device=self.dev)

        def fn(x0):
            a = x0.float() * self.a_std + self.a_mean
            target = disp
            if radius_cm is not None:
                target = trust_target(a, Steer(disp=disp, n=n, method="trust", radius=radius_cm / 100.0, seg=seg))
            a = project_env(a, target, n, GAIN, None, seg=seg)
            a[..., :3] = a[..., :3].masked_fill(hold[..., None], 0.0)
            if g is not None:                              # the commanded grip where there is one (0: the model's)
                a[..., 6] = torch.where(g[:, None] != 0, g[:, None], a[..., 6])
            return ((a - self.a_mean) / self.a_std).to(x0.dtype)
        return fn

    def _flow(self, kind, steps, disp_cm, grip, text, hist, past, st, t3, t2):
        """Flow-reversal steering of one batch (normalized chunks): see ``policy``."""
        from vlmrl.flexpi.steer import GAIN, SPEED, steps_for, straight_env
        cfg, B = self.cfg, hist.shape[0]
        cams = (cfg.cameras,) if cfg.cameras > 1 else ()
        noise = (torch.randn((B, *cams, cfg.latent_channels, cfg.latent_size, cfg.latent_size), device=self.dev,
                             generator=self.gen), torch.randn((B, cfg.state_dim), device=self.dev, generator=self.gen))
        kw = dict(target=t3, target2d=t2)
        q = self._adv(B)
        _, _, _, a0 = sample(self.model, self.ab, steps, "policy", text, hist, past, st, generator=self.gen,
                             guidance=self.guidance, obs_noise=noise, **kw, **q)
        disp = np.asarray(disp_cm, np.float64) / 100.0
        n = steps_for(np.linalg.norm(disp, axis=1), SPEED, self.H)
        ref = torch.as_tensor(straight_env(disp, n, self.H, GAIN)[..., :3], device=self.dev)
        xyz = lambda x: torch.cat([(ref - self.a_mean[:3]) / self.a_std[:3], x[..., 3:]], -1).to(x.dtype)
        abar = xyz(a0)                                     # the path's xyz; the model's orientation and grip
        z = invert(self.model, self.ab, steps, abar, text, hist, past, st, noise,
                   exact_iters=0 if kind == "flowsoft" else 3, adv=q.get("adv"), **kw)
        _, _, _, a = sample(self.model, self.ab, steps, "policy", text, hist, past, st, generator=self.gen,
                            guidance=self.guidance, obs_noise=noise, action_init=z,
                            x0_fn=xyz if kind == "flowhold" else None, **kw, **q)
        if grip is not None:                               # the commanded grip where there is one (0: the model's)
            g = torch.as_tensor(np.asarray(grip, np.float32), device=self.dev)
            raw = a * self.a_std + self.a_mean
            raw[..., 6] = torch.where(g[:, None] != 0, g[:, None], raw[..., 6])
            a = (raw - self.a_mean) / self.a_std
        return a

    @torch.no_grad()
    def policy(self, states: list[dict], disp_cm=None, grip=None, mode: str = "3d", steps: int | None = None,
               unconditional: bool = False, project: str | None = None, radius_cm: float = 3.0,
               seg: int | None = 8) -> np.ndarray:
        """Chunks (N, H, 7) of native actions (arm clipped to [-1, 1], gripper -1 / +1). ``project``: ``trust`` /
        ``project`` the chunks onto the remaining displacement while they are sampled (Flex-π's recipe), or
        flow-reversal steering (Tang et al. 2026): the policy's own chunk with its xyz replaced by the straight path
        to the remaining displacement, inverted to noise by the deterministic sampler and denoised again (``flow``:
        exact reversal, ``flowsoft``: one backward-Euler pass, ``flowhold``: exact, with the xyz held on the path
        while the rest is regenerated). ``mode`` chooses the policy underneath (``none`` unsteered, ``3d`` / ``2d``
        steered as well)."""
        out = []
        for i in range(0, len(states), self.bs):
            ss = states[i:i + self.bs]
            hist, past, st, text = self._batch(ss)
            if unconditional:
                text = torch.zeros_like(text)
            sl = slice(i, i + self.bs)
            d = None if disp_cm is None else np.asarray(disp_cm)[sl]
            g = None if grip is None else np.asarray(grip)[sl]
            t3, t2 = self.targets(ss, d, g, mode)
            fn = None
            k = steps or self.policy_steps
            if project in ("flow", "flowsoft", "flowhold"):
                a = self._flow(project, k, d, g, text, hist, past, st, t3, t2)
                out.append((a * self.a_std + self.a_mean).cpu().numpy())
                continue
            if project is not None:
                fn = self._projector(d, g, radius_cm if project == "trust" else None, seg)
            _, _, _, a = sample(self.model, self.ab, k, "policy", text, hist, past, st,
                                generator=self.gen, target=t3, target2d=t2, guidance=self.guidance, x0_fn=fn,
                                **self._adv(len(ss)), **self._noise(len(ss)))
            out.append((a * self.a_std + self.a_mean).cpu().numpy())
        a = np.concatenate(out).astype(np.float32)
        a[..., :6] = np.clip(a[..., :6], -1, 1)
        a[..., 6] = np.where(a[..., 6] >= 0, 1.0, -1.0)
        return a

    @torch.no_grad()
    def world(self, states: list[dict], chunks) -> tuple[list[dict], dict]:
        """Imagine the chunks (N, H, 7): next states, and extras ``success_prob``, ``value`` (if the model has the
        head), ``state`` (N, 14 raw)."""
        chunks = np.asarray(chunks, np.float32)
        nxt, succ, vals, raw = [], [], [], []
        for i in range(0, len(states), self.bs):
            ss, cc = states[i:i + self.bs], chunks[i:i + self.bs]
            hist, past, st, text = self._batch(ss)
            a = (torch.as_tensor(cc, device=self.dev) - self.a_mean) / self.a_std
            z, s, logit, _ = sample(self.model, self.ab, self.sample_steps, "world", text, hist, past, st, action=a,
                                    generator=self.gen)
            s_raw = (s * self.s_std + self.s_mean).cpu().numpy()
            logit = logit.float()
            v = torch.sigmoid(logit[:, 1]).cpu().numpy() if logit.dim() == 2 else np.zeros(len(ss))
            p = torch.sigmoid(logit[:, 0] if logit.dim() == 2 else logit).cpu().numpy()
            fr = self.decode(z)
            for j, x in enumerate(ss):
                nxt.append(self._push(x, z[j], cc[j], s_raw[j], fr[j], p[j], v[j]))
            succ.append(p)
            vals.append(v)
            raw.append(s_raw)
        return nxt, {"success_prob": np.concatenate(succ), "value": np.concatenate(vals), "state": np.concatenate(raw)}


PLAN_MARGIN_CM = 0.25          # track="plan": the stop ball's slack (the trust projection ends the plan on its surface)


def imagine_moves(wam: NativeWAM, states: list[dict], targets_cm, grips, mode: str = "3d", tol_cm: float = 1.5,
                  max_chunks: int = 4, project: str | None = None, radius_cm: float = 3.0, seg: int | None = 8,
                  trace: list | None = None, track: str = "world", stop_first: bool = False) -> tuple[list[dict], dict]:
    """Execute one VLM move per state in imagination: the steered policy and the world mode in a closed loop, each
    chunk re-conditioned on the remaining displacement to ``targets_cm`` (N, 3; world, cm), ``grips`` (N,) LIBERO's
    sign (0: keep). ``project`` (``trust`` / ``project``): the chunks projected onto the remaining displacement as the
    simulator's ``wamtrust`` / ``wamproject`` movers do: move with the gripper as it is until within the tolerance
    (trust: at least ``radius_cm``), then one chunk setting the new grip. ``trace``: a list that gets every chunk's
    (state indices, chunks, next states). ``track``: where the loop thinks the hand is, for the remaining displacement
    and the stop: ``world`` the imagined state's hand; ``plan`` the start's hand plus the chunks' displacement under
    the OSC gain model (``steer.displacement``: the commands the real executor would issue, the world model rendering
    their consequences). ``stop_first``: a target already within the tolerance gets no chunk (as the real ``Mover``
    checks before its first chunk; otherwise imagination runs one chunk of the policy's own motion where the simulator
    does nothing), only the grip change if the move asks for one. Returns the final states and per-state ``chunks``
    done, ``reached`` and the last chunk's ``success_prob`` / ``value``."""
    from vlmrl.flexpi.steer import GAIN
    assert track in ("world", "plan"), track
    targets_cm = np.asarray(targets_cm, np.float64)
    grips = np.asarray(grips, np.float32)
    live = list(range(len(states)))
    states = list(states)
    n = np.zeros(len(states), int)
    reached = np.zeros(len(states), bool)
    tol = max(tol_cm, radius_cm) if project == "trust" else tol_cm
    cur = np.array([np.sign(s["past"][-1, 6]) or -1.0 for s in states], np.float32)     # the gripper as commanded
    phase1 = cur if project is not None else grips
    plan = np.stack([s["state"][NATIVE_HAND] for s in states]).astype(np.float64)       # cm
    hand = lambda i: plan[i] if track == "plan" else states[i]["state"][NATIVE_HAND]

    def run(live, g):
        ss = [states[i] for i in live]
        disp = targets_cm[live] - np.stack([hand(i) for i in live])
        chunks = wam.policy(ss, disp, g, mode, project=project, radius_cm=radius_cm, seg=seg)
        nxt, _ = wam.world(ss, chunks)
        if trace is not None:
            trace.append((list(live), chunks, nxt))
        for k, i in enumerate(live):
            states[i] = nxt[k]
            n[i] += 1
            plan[i] += 100.0 * np.asarray(chunks[k], np.float64)[:, :3].sum(0) * GAIN
        return chunks

    if stop_first and project is not None:
        near = [i for i in live if np.linalg.norm(targets_cm[i] - hand(i)) < tol]
        reached[near] = True
        live = [i for i in live if i not in set(near)]
    for _ in range(max_chunks):
        if not live:
            break
        chunks = run(live, phase1[live])
        still = []
        for k, i in enumerate(live):
            d = np.linalg.norm(targets_cm[i] - hand(i))
            grip_ok = project is not None or grips[i] == 0 or np.sign(chunks[k][-1, 6]) == np.sign(grips[i])
            if d < tol + (PLAN_MARGIN_CM if track == "plan" else 0.0) and grip_ok:   # trust puts the plan's end on
                                                                   # the ball's surface: within it, up to rounding
                reached[i] = True
            else:
                still.append(i)
        live = still
    if project is not None:                                # then the grip, where the move changes it
        change = [i for i in range(len(states)) if grips[i] != 0 and grips[i] != cur[i]]
        if change:
            run(change, grips[change])
    return states, {"chunks": n, "reached": reached, "success_prob": np.array([s["success"] for s in states]),
                    "value": np.array([s["value"] for s in states])}


class NativeWAMRuntime:
    """``NativeWAM`` behind Flex-π's runtime interface (``vlmrl.flexpi.libero_sim.Mover``, ``vlmrl.flexpi.server``):
    requests carry the current observation (``libero_inputs``) and the previous chunk's (``prev``); ``chunks``
    answers a batch, steered by the requests' displacements (``Steer.disp``, m) and grips per the method."""

    def __init__(self, checkpoint: str | None, device: str | None = None, policy_steps: int = 10, seed: int = 0,
                 horizon: int | None = None, size: int | None = None, no_wrist: bool = False, guidance: float = 1.0,
                 trust_base: str = "none", q: float | None = None, q_guidance: float = 1.0, fixed_noise: bool = False):
        """``checkpoint=None``: inputs only (a simulator worker), with the model's ``horizon`` and frame ``size``.
        ``trust_base``: the policy the ``wamtrust`` / ``wamproject`` methods project (``none``: unsteered; ``3d``:
        steered toward the command too)."""
        self.trust_base = trust_base
        self.wam = NativeWAM(checkpoint, device=device, policy_steps=policy_steps, seed=seed, no_wrist=no_wrist,
                             guidance=guidance, q=q, q_guidance=q_guidance, fixed_noise=fixed_noise) if checkpoint else None
        self.horizon = self.wam.H if self.wam else int(horizon)
        self.size = self.wam.size if self.wam else int(size)

    def prompt(self, instruction: str) -> str:
        return instruction

    def inputs_from_libero(self, obs: dict, env) -> dict:
        from vlmrl.flexpi.libero_sim import goal_entities
        names = getattr(env, "_wam_goal_names", None)
        if names is None:
            names = env._wam_goal_names = goal_entities(env)
        return libero_inputs(obs, env, names, self.size)

    def chunks(self, inputs: Sequence[dict], prompts: Sequence[str], steer=None, max_batch: int | None = None,
               method: str = "wam") -> list[np.ndarray]:
        """One chunk (H, 7) per request. A request's ``prev`` = (frames, chunk) of the slot's previous chunk (None at
        an episode's start) gives the model its history."""
        w = self.wam
        states = []
        for inp, text in zip(inputs, prompts):
            prev = inp.get("prev")
            cur = w.init([inp], [text])[0]
            if prev is not None:
                zp = w.encode([prev[0]])[0]
                cur["z"] = torch.cat([zp[None].repeat(w.cfg.history - 1, *[1] * zp.dim()), cur["z"][-1:]])
                cur["past"] = np.asarray(prev[1], np.float32)
            states.append(cur)
        method = getattr(steer, "method", method) if steer is not None else "wampolicy"
        if method == "wampolicy" or steer is None:
            return list(w.policy(states, mode="none"))
        disp = np.asarray(steer.disp, np.float64) * 100.0
        grip = np.zeros(len(states)) if steer.grip is None else np.asarray(steer.grip, np.float32)
        if method in ("wamtrust", "wamproject", "wamflow", "wamflowsoft", "wamflowhold"):
            return list(w.policy(states, disp, grip, self.trust_base, project=method[3:],
                                 radius_cm=100.0 * float(getattr(steer, "radius", 0.03)), seg=steer.seg))
        return list(w.policy(states, disp, grip, "2d" if method == "wam2d" else "3d"))


def make_native_wam(cfg=None, checkpoint: str = "", device: str | None = None, sample_steps: int = 10,
                    policy_steps: int = 10, max_chunks: int = 4, tol_cm: float = 1.5, vlm_size: int = 256,
                    mode: str = "3d", seed: int = 0, project: str | None = None, radius_cm: float = 3.0,
                    track: str = "world", start_grip: bool = True, stop_first: bool = True, scorer: str = "",
                    scorer_k: float = 0.0) -> "NativeLiberoWAM":
    """Factory for ``env=libero_wam`` (``wam="vlmrl.wam.native_wam:make_native_wam"``, ``wam_kwargs={checkpoint:
    ...}``, ``dataset_loader="vlmrl.wam.native:native_records"``): every VLM move is executed in imagination.
    ``mode`` / ``project`` / ``radius_cm`` / ``track``: ``imagine_moves``' executor (e.g. ``mode=none project=trust``:
    the simulator's ``wamtrust`` with its default base, as ``vlmrl.flexpi.server --method wamtrust`` executes).
    ``start_grip``: an episode starts with the gripper as the start record had it (``native_records``' ``grip``), as
    the real executor holds it; False: open (before this fix, imagination opened a closed gripper during the first
    move); ``stop_first``: a move whose target is already within the tolerance does nothing, as in the simulator
    (``imagine_moves``; before, imagination ran one chunk of the policy's own motion). ``scorer``: value experts
    (``vlmrl.wam.value_experts``, ``scripts/wam_value_experts.py train``) scoring each imagined move: extras ``q`` = Q
    of the move's last chunk (the ensemble mean minus ``scorer_k`` x its std; reward ``wam_q``), ``q_std``, ``v_end``
    = V of the final imagined state."""
    assert checkpoint, "make_native_wam needs wam_kwargs.checkpoint"
    from vlmrl.remote import local_copy
    return NativeLiberoWAM(local_copy(checkpoint), device=device, sample_steps=sample_steps, policy_steps=policy_steps,
                           max_chunks=max_chunks, tol_cm=tol_cm, max_delta=getattr(cfg, "max_delta", 15.0),
                           vlm_size=vlm_size, mode=mode, seed=seed, project=project, radius_cm=radius_cm, track=track,
                           start_grip=start_grip, stop_first=stop_first, scorer=local_copy(scorer) if scorer else "",
                           scorer_k=scorer_k)


class NativeLiberoWAM:
    """``vlmrl.envs.world_model.WorldActionModel`` over ``NativeWAM``: an action is a VLM move (dx, dy, dz cm in the
    move frame, grip < 0 close / > 0 open / 0 keep), executed by ``imagine_moves``. Extras are what
    ``vlmrl.envs.libero_wam.libero_obs`` and the WAM rewards read: ``state`` (hand cm + gripper opening),
    ``object_offset`` / ``goal_offset`` (move frame, cm), ``moved``, ``success_prob`` / ``success`` / ``done``,
    ``value``, ``chunks``."""

    def __init__(self, checkpoint: str, device=None, sample_steps: int = 10, policy_steps: int = 10,
                 max_chunks: int = 4, tol_cm: float = 1.5, max_delta: float = 15.0, vlm_size: int = 256,
                 mode: str = "3d", seed: int = 0, project: str | None = None, radius_cm: float = 3.0,
                 track: str = "world", start_grip: bool = True, stop_first: bool = True, scorer: str = "",
                 scorer_k: float = 0.0):
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.wam = NativeWAM(ck, device=device, sample_steps=sample_steps, policy_steps=policy_steps, seed=seed)
        self.R = np.asarray(ck["frame"], np.float64)                     # columns: move axes in world coordinates
        self.max_chunks, self.tol, self.max_delta, self.size, self.mode = max_chunks, tol_cm, max_delta, vlm_size, mode
        self.project, self.radius, self.track, self.start_grip = project, radius_cm, track, start_grip
        self.stop_first = stop_first
        self.scorer, self.scorer_k = None, scorer_k
        if scorer:
            from vlmrl.wam.value_experts import ValueScorer
            self.scorer = ValueScorer(scorer, self.wam)
        self.record = None              # a list: every step appends its moves (start / end states, chunk trace, extras)

    def _image(self, frame):
        if frame.shape[0] == self.size:
            return frame
        from PIL import Image
        return np.asarray(Image.fromarray(frame).resize((self.size, self.size), Image.BILINEAR))

    def init(self, start_states):
        out = self.wam.init([{"frames": s["frames"], "state": s["native_state"], "cam": s.get("cam"),
                              "grip": s.get("grip") if self.start_grip else None}
                             for s in start_states], [s.get("instruction", "") for s in start_states])
        for k, (s, st) in enumerate(zip(out, start_states)):
            s["_start"], s["_slot"] = st, k          # carried by every later state of the episode (``record``)
        return out

    def render(self, states):
        return [self._image(s["frame"]) for s in states]

    def _extras(self, s, hand0):
        st = s["state"]
        hand = st[NATIVE_HAND].astype(np.float64)
        rel = lambda p: (self.R.T @ (np.asarray(p, np.float64) - hand)).astype(np.float32) \
            if np.isfinite(p).all() else None
        return {"state": np.r_[hand, np.clip(st[6] / 4.0, 0, 1)].astype(np.float32), "object_offset": rel(st[8:11]),
                "goal_offset": rel(st[11:14]), "moved": (self.R.T @ (hand - hand0)).astype(np.float32)}

    def step(self, states, actions):
        acts = np.asarray(actions, np.float32).reshape(len(states), -1)
        d = acts[:, :3] * np.minimum(1.0, self.max_delta / np.maximum(np.linalg.norm(acts[:, :3], axis=1), 1e-8))[:, None]
        hand0 = np.stack([s["state"][NATIVE_HAND] for s in states]).astype(np.float64)
        targets = hand0 + d @ self.R.T                                   # move frame -> world, cm
        grips = np.where(np.abs(acts[:, 3]) < 1e-6, 0.0, np.where(acts[:, 3] < 0, 1.0, -1.0))   # VLM -> LIBERO sign
        trace = [] if (self.scorer is not None or self.record is not None) else None
        end, info = imagine_moves(self.wam, list(states), targets, grips, self.mode, self.tol, self.max_chunks,
                                  project=self.project, radius_cm=self.radius, track=self.track, trace=trace,
                                  stop_first=self.stop_first)
        ex = [self._extras(s, h) for s, h in zip(end, hand0)]
        p = info["success_prob"]
        extras = {k: [e[k] for e in ex] for k in ex[0]} if ex else {}
        extras.update(success=p >= 0.5, success_prob=p, done=p, value=info["value"], chunks=info["chunks"])
        if self.scorer is not None and len(states):
            from vlmrl.wam.value_experts import GAMMA, last_chunks
            pre, nxt, ch = last_chunks(list(states), trace)
            moved = [i for i in range(len(states)) if pre[i] is not None]
            q, sd = np.zeros(len(states)), np.zeros(len(states))
            if moved:
                q[moved], sd[moved] = self.scorer.q([pre[i] for i in moved], [nxt[i] for i in moved],
                                                    [ch[i] for i in moved])
            v_end = self.scorer.v(end)
            for i in range(len(states)):           # a move without a chunk: the state's last chunk is still the
                if pre[i] is None:                 # previous move's (or, at the start, gamma^H V of the real start)
                    q[i], sd[i] = states[i].get("_q", (GAMMA ** self.wam.H * v_end[i], 0.0))
                end[i] = {**end[i], "_q": (float(q[i]), float(sd[i]))}
            extras.update(q=q - self.scorer_k * sd, q_mean=q, q_std=sd, v_end=v_end)
        if self.record is not None:
            self.record.append({"states": list(states), "end": end, "trace": trace, "targets": targets,
                                "grips": grips, "actions": acts, "extras": extras})
        return end, self.render(end), extras
