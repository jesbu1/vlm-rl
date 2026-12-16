"""Imagine, then act: steer Flex-π's imagined visual future toward a command and let its action expert act on it.

Flex-π's visual streams (RGB latents, DINOv3 features, pointmaps) never attend to its action stream, but in its joint
regimes (trained with ``p_jv = p_jd = p_jp = 0.5`` and independent per-stream noise levels) the action tokens attend to
the whole visual future, at any noise level: the action expert is a noise-aware inverse-dynamics model of the future
it is shown. So the command can be put into the *future* instead of the actions:

1. ``imagine``: denoise the visual future (actions not yet sampled). With a command, every step is guided (classifier
   guidance with the action expert as the classifier): the action expert's posterior-mean chunk given the current
   noisy future, ``a0 = eps - v_a`` at action noise 1, is read out as a hand displacement (``GAIN``), and the visual
   latents take a gradient step lowering its squared error to the command (backpropagated through the joint MoT).
2. ``act``: denoise the action chunk reading that (clean) future. The imagined future is then Flex-π's prediction of
   its own execution of these actions, with no new conditioning learned.

``act`` with a recorded future measures the action expert as an inverse-dynamics model (``scripts/flexpi_imagine_act.py
idm``). Pure torch around ``vlmrl.flexpi.runtime.FlexPi``.
"""
from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass

import numpy as np
import torch

from vlmrl.flexpi.steer import GAIN, Steer, sample_chunks

VIS = ("v", "d", "p")


@contextlib.contextmanager
def joint(model, on: bool = True):
    """Flex-π's joint regime (action tokens attend to every visual token) for the duration."""
    old = (model.joint_video, model.joint_dino, model.joint_pointmap)
    model.joint_video = model.joint_dino = model.joint_pointmap = on
    try:
        yield
    finally:
        model.joint_video, model.joint_dino, model.joint_pointmap = old


def future_from_sample(fp, sample: dict) -> tuple[dict, dict]:
    """A recorded window (``scripts/flexpi_wm_train.Windows.sample``) -> (anchors, clean visual latents {v, d, p}):
    the first frame's latents and the text + proprio context, as ``FlexPi.anchors`` gives them, and all frames'."""
    with torch.no_grad():
        inp = fp.model.build_inputs(sample)
    fut = {"v": inp["input_latents"], "d": inp["dino_features"], "p": inp["pointmap_raw"]}
    anc = {k: fut[k][:, :, 0:1] for k in VIS}
    anc.update(context=inp["context"], cmask=inp["context_mask"])
    return anc, fut


def latent_shapes(fp, anc: dict) -> dict:
    """Shapes of the visual latents of a full future (first frame included) for anchors ``anc``."""
    m = fp.model
    lt = (int(fp.cfg.data.train.num_frames) - 1) // int(fp.cfg.data.train.action_video_freq_ratio)
    lt = lt // m.vae.temporal_downsample_factor + 1
    nd = 1 + len(range(1, lt, m.dino_temporal_stride))
    B = anc["v"].shape[0]
    return {"v": (B, anc["v"].shape[1], lt, *anc["v"].shape[3:]), "d": (B, anc["d"].shape[1], nd, *anc["d"].shape[3:]),
            "p": (B, anc["p"].shape[1], lt, *anc["p"].shape[3:])}


def clamp(anc: dict, x: dict) -> dict:
    """The visual latents with their first frame set to the observation's."""
    return {**x, **{k: torch.cat([anc[k].to(x[k].dtype), x[k][:, :, 1:]], 2) for k in VIS if k in x}}


def schedules(fp, steps: int) -> dict[str, list[float]]:
    """Each stream's noise levels for ``steps`` Euler steps (Flex-π's shifted schedules), ending at 0."""
    m = fp.model
    sch = {"v": m.infer_video_scheduler, "d": m.infer_dino_scheduler, "p": m.infer_pointmap_scheduler,
           "a": m.infer_action_scheduler}
    return {k: [float(t) / sc.num_train_timesteps for t in sc.build_inference_schedule(steps, device="cpu",
                                                                                         dtype=torch.float32)[0]] + [0.0]
            for k, sc in sch.items()}


def _t(fp, s: float | torch.Tensor, B: int) -> torch.Tensor:
    n = fp.model.infer_video_scheduler.num_train_timesteps
    if torch.is_tensor(s):
        return (s.float() * n).to(fp.device, torch.bfloat16).reshape(B)
    return torch.full((B,), s * n, device=fp.device, dtype=torch.bfloat16)


def forward(fp, x: dict, s: dict, anc: dict):
    """The joint forward: velocities (v, d, p, a) of latents ``x`` at per-stream noise levels ``s`` (floats or [B]);
    ``anc["cmd"]``: command features for a command-conditioned model (``vlmrl.flexpi.cond``)."""
    B = x["v"].shape[0]
    t = {k: _t(fp, s[k], B) for k in ("v", "d", "p", "a")}
    if anc.get("cmd") is None:
        return fp._joint_velocity(x, t, anc)
    m = fp.model
    return m._predict_joint_noise_unified_impl(
        latents_video=x["v"], latents_dino=x["d"], latents_pointmap=x["p"], latents_action=x["a"],
        timestep_video=t["v"], timestep_dino=t["d"], timestep_pointmap=t["p"], timestep_action=t["a"],
        context=anc["context"], context_mask=anc["cmask"],
        fuse_vae_embedding_in_latents=bool(getattr(m.video_expert, "fuse_vae_embedding_in_latents", False)),
        cmd=anc["cmd"])


def noised(x0: torch.Tensor, s: float, gen: torch.Generator | None = None) -> torch.Tensor:
    eps = torch.randn(x0.shape, generator=gen).to(x0.device, x0.dtype)
    return ((1 - s) * x0.float() + s * eps.float()).to(x0.dtype)


def act(fp, anc: dict, fut: dict, s_vis: float = 0.0, steer: Steer | None = None, steps: int | None = None,
        noise: torch.Tensor | None = None, gen: torch.Generator | None = None) -> np.ndarray:
    """Env-action chunks [B, H, 7] from the action expert reading the visual future ``fut`` (clean latents {v, d, p},
    first frame included), held at noise level ``s_vis`` (1: no future, the policy's prior), in the joint regime;
    ``steer`` as in ``FlexPi.chunks`` (e.g. ``trust``)."""
    m = fp.model
    B = anc["v"].shape[0]
    gen = gen or fp.gen
    x = clamp(anc, {k: (fut[k] if s_vis == 0 else noised(fut[k], s_vis, gen)).to(torch.bfloat16) for k in VIS})
    if noise is None:
        noise = torch.randn((B, fp.horizon, m.action_expert.action_dim), generator=gen)
    noise = m._zero_padded_action(noise.to(fp.device, torch.bfloat16))

    def velocity(xa, s):
        with joint(m):
            return forward(fp, {**x, "a": xa}, {"v": s_vis, "d": s_vis, "p": s_vis, "a": s}, anc)[3]

    z = sample_chunks(velocity, fp.codec, noise, fp.sigmas(steps), steer)
    return fp.to_env(z)


@dataclass
class Guide:
    """Classifier guidance of the imagined future toward a hand displacement ``disp`` [B, 3] (m, world frame) over
    the chunk's first ``n`` [B] steps. Each denoising step moves the visual latents against the gradient of the
    action expert's squared displacement error, ``iters`` times, by ``scale`` RMS per element (the latents' noise has
    unit RMS) or the first-order step to zero error if that is shorter; ``keys``: which visual streams are moved; ``until``: guide only while the video noise level is
    above this (late steps only sharpen)."""
    disp: np.ndarray
    n: np.ndarray
    scale: float = 0.1
    iters: int = 1
    keys: tuple = VIS
    until: float = 0.0
    gain: np.ndarray = None
    checkpoint: bool = True            # recompute Flex-π's blocks in the backward (a few GB instead of ~15 per sample)

    def __post_init__(self):
        self.gain = GAIN.copy() if self.gain is None else np.asarray(self.gain)


def idm_displacement(fp, a0: torch.Tensor, n) -> torch.Tensor:
    """Hand displacement [B, 3] (m) of normalized action chunks' first ``n`` steps (``GAIN``)."""
    a = fp.codec.to_env(a0)
    mask = (torch.arange(a.shape[1], device=a.device)[None] < torch.as_tensor(np.array(n).reshape(-1),
                                                                             device=a.device)[:, None]).float()
    return (a[..., :3] * mask[..., None]).sum(1) * torch.as_tensor(GAIN, dtype=torch.float32, device=a.device)


def imagine(fp, anc: dict, steps: int = 8, guide: Guide | None = None, x_init: dict | None = None,
            s_start: float = 1.0, gen: torch.Generator | None = None, log: list | None = None,
            cfg: float = 1.0) -> dict:
    """Denoise a visual future (clean latents {v, d, p}, first frame clamped) from the anchors, optionally guided
    toward ``guide``'s displacement. ``x_init`` with ``s_start`` < 1: start from those latents noised to ``s_start``
    (SDEdit). The action stream is a fixed noise sample at level 1 throughout (its posterior mean is the guidance's
    readout). ``log``: appended per step with the readout's error (m). With command features (``anc["cmd"]``, a
    command-conditioned model), ``cfg`` != 1 is classifier-free guidance on the command (``uncond + cfg * (cond -
    uncond)``)."""
    m = fp.model
    gen = gen or fp.gen
    shapes = latent_shapes(fp, anc)
    B = anc["v"].shape[0]
    sig = schedules(fp, steps)
    start = 0
    rn = lambda shp: torch.randn(shp, generator=gen).to(fp.device, torch.bfloat16)
    if x_init is not None and s_start < 1.0:
        start = int(np.argmin([abs(s - s_start) for s in sig["v"][:-1]]))
        x = {k: noised(x_init[k].to(torch.bfloat16), sig[k][start], gen) for k in VIS}
    else:
        x = {k: rn(shapes[k]) for k in VIS}
    x = clamp(anc, x)
    eps_a = m._zero_padded_action(rn((B, fp.horizon, m.action_expert.action_dim)))
    for i in range(start, steps):
        s = {k: sig[k][i] for k in VIS}
        s["a"] = 1.0
        if guide is not None and sig["v"][i] > guide.until:
            for _ in range(guide.iters):
                x = guide_step(fp, x, s, anc, eps_a, guide, log)
        with torch.no_grad(), joint(m):
            pv, pd, pp, _ = forward(fp, {**x, "a": eps_a}, s, anc)
            if cfg != 1.0 and anc.get("cmd") is not None:
                uv, ud, up, _ = forward(fp, {**x, "a": eps_a}, s, {**anc, "cmd": None})
                pv, pd, pp = (u.float() + cfg * (c.float() - u.float()) for c, u in ((pv, uv), (pd, ud), (pp, up)))
        for k, v in (("v", pv), ("d", pd), ("p", pp)):
            x[k] = (x[k].float() + (sig[k][i + 1] - sig[k][i]) * v.float()).to(torch.bfloat16)
        x = clamp(anc, x)
    return x


def guide_step(fp, x: dict, s: dict, anc: dict, eps_a: torch.Tensor, g: Guide, log: list | None = None,
               micro: int = 1) -> dict:
    """One guidance step on the visual latents ``g.keys`` (see ``Guide``), ``micro`` samples per backward."""
    m = fp.model
    B = x["v"].shape[0]
    target = torch.as_tensor(np.asarray(g.disp, np.float32).reshape(-1, 3), device=fp.device)
    n = np.broadcast_to(np.asarray(g.n).reshape(-1), (B,))
    errs, grads = [], {k: [] for k in g.keys}
    for b in range(0, B, micro):
        sl = slice(b, b + micro)
        xs = {k: x[k][sl].detach().float().requires_grad_(k in g.keys) for k in VIS}
        sub = {k: (v[sl] if torch.is_tensor(v) and v.shape[0] == B else v) for k, v in anc.items()}
        was = m.mot.training
        m.mot.train(g.checkpoint)                                         # Flex-π checkpoints its blocks in train mode
        try:
            with torch.enable_grad(), joint(m):
                _, _, _, pa = forward(fp, {**{k: v.to(torch.bfloat16) for k, v in xs.items()}, "a": eps_a[sl]}, s, sub)
                a0 = eps_a[sl].float() - pa.float()                       # x0 = x - s v at s = 1
                err = idm_displacement(fp, a0, n[sl]) - target[sl]        # [b, 3] m
                gr = torch.autograd.grad(0.5 * (err ** 2).sum(), [xs[k] for k in g.keys], allow_unused=True)
        finally:
            m.mot.train(was)
        errs.append(err.detach())
        for k, v in zip(g.keys, gr):
            grads[k].append(torch.zeros_like(xs[k]) if v is None else v)
    if log is not None:
        log.append(torch.cat(errs).norm(dim=1).cpu().numpy())
    gr = {k: torch.cat(grads[k]) for k in g.keys}
    for k in g.keys:
        gr[k][:, :, 0:1] = 0                                               # the first frame is the observation
    gn = sum(v.flatten(1).pow(2).sum(1) for v in gr.values()).sqrt().clamp(min=1e-12)        # [B]
    numel = sum(v[0].numel() for v in gr.values())
    loss = 0.5 * torch.cat(errs).pow(2).sum(1)
    # a step of RMS ``scale`` per element, but no longer than the first-order step to zero error (loss / |grad|)
    length = torch.minimum(torch.full_like(gn, g.scale * numel ** 0.5), loss / gn)
    out = dict(x)
    for k in g.keys:
        step = (length / gn).view(-1, *[1] * (gr[k].ndim - 1)) * gr[k]
        out[k] = (x[k].float() - step).to(torch.bfloat16)
    return clamp(anc, out)


def imagine_then_act(fp, anc: dict, cmd: Steer | None, steps: int = 8, guide_scale: float = 0.1,
                     guide_iters: int = 1, act_steer: Steer | None = None, until: float = 0.0,
                     gen: torch.Generator | None = None) -> dict:
    """Imagine the future of a command (``cmd.disp`` over ``cmd.n`` steps; None: Flex-π's own future), then act on
    it (``act_steer``: optionally project the acted chunk too, e.g. ``trust``). Returns the clean visual latents,
    the chunk [B, H, 7], the guidance log and the time taken."""
    t0 = time.time()
    log: list = []
    g = None if cmd is None else Guide(disp=cmd.disp, n=cmd.n, scale=guide_scale, iters=guide_iters, until=until)
    x = imagine(fp, anc, steps=steps, guide=g, gen=gen, log=log)
    chunk = act(fp, anc, x, 0.0, steer=act_steer, gen=gen)
    return {"latents": x, "action": chunk, "log": np.array(log) if log else None, "sec": time.time() - t0}
