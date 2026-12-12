"""Steering the Metaworld WAM through its flows instead of feeding it moves.

* **Inverse dynamics** (``inverse_dynamics``): find the move whose predicted next hand position is a target, by
  differentiating through the world model's deterministic DDIM sampler (fixed noise) and optimizing the move. The model
  was trained only as a world model (move -> next state) and a policy (state -> expert move), never on "next state ->
  move", so this inverts its world-model flow rather than sampling an inverse-dynamics head.
* **Projection onto the data** (``project``): take a commanded move, noise it to a level (``strength`` in [0, 1] of the
  diffusion schedule) and denoise it with the WAM's *policy*, conditioned on the current frame and state: a move near
  the command that looks like the moves the model learned. ``mode="sdedit"`` adds fresh noise (SDEdit);
  ``mode="invert"`` runs the policy's DDIM flow backwards to that level (deterministic) and then forwards again.
  ``strength=1`` with SDEdit is the WAM's own policy; ``strength=0`` returns the command.

Moves are the env's: (dx, dy, dz) cm in the camera frame and grip (< 0 close, > 0 open, 0 keep); positions are hand xyz in
Metaworld's world frame (cm), as in ``Obs.state``.
"""
from __future__ import annotations

import numpy as np
import torch

from vlmrl.wam.adapter import MetaWorldWAM
from vlmrl.wam.data import clip_move


def _obs_noise(wam: MetaWorldWAM, B: int, generator=None):
    cfg = wam.cfg
    z = torch.randn(B, cfg.latent_channels, cfg.latent_size, cfg.latent_size, device=wam.dev, generator=generator)
    s = torch.randn(B, cfg.state_dim, device=wam.dev, generator=generator)
    return z, s


def _forward(wam, z, a, s, t_obs, t_act, cond):
    with torch.autocast(wam.dev.type, dtype=torch.bfloat16, enabled=wam.dev.type == "cuda"):
        return [o.float() for o in wam.model(z, a, s, t_obs, t_act, *cond)]


def _ddim(x, v, a, a_prev):
    x0, eps = a.sqrt() * x - (1 - a).sqrt() * v, (1 - a).sqrt() * x + a.sqrt() * v
    return a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps, x0, eps


def predict_next_state(wam: MetaWorldWAM, states, a_norm: torch.Tensor, steps: int = 5, noise=None) -> torch.Tensor:
    """The world model's next low-dim state (raw units) for normalized moves ``a_norm`` [B, 4], differentiable in
    ``a_norm`` (deterministic DDIM from the given or fresh noise)."""
    hist, past, st, text = wam._batch(states)
    cond = (text, hist, past, st)
    B, T = len(states), len(wam.ab)
    z, s = noise if noise is not None else _obs_noise(wam, B, wam.gen)
    ts = torch.linspace(T - 1, 0, steps, device=wam.dev).round().long()
    t0 = torch.zeros(B, device=wam.dev, dtype=torch.long)
    for i, t in enumerate(ts):
        vz, _, vs, _ = _forward(wam, z, a_norm, s, t.expand(B), t0, cond)
        a_prev = wam.ab[ts[i + 1]] if i + 1 < steps else torch.ones((), device=wam.dev)
        z, _, _ = _ddim(z, vz, wam.ab[t], a_prev)
        s, _, _ = _ddim(s, vs, wam.ab[t], a_prev)
    return s * wam.s_std + wam.s_mean


def inverse_dynamics(wam: MetaWorldWAM, states, targets_world, iters: int = 40, lr: float = 0.05, steps: int = 5,
                     grip: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Moves (N, 4) whose predicted next hand position is ``targets_world`` (N, 3), starting from the straight move.
    Returns (moves, predicted hand after the move, the straight moves)."""
    hand = np.stack([np.asarray(s["state"][:3], np.float64) for s in states])
    straight = np.stack([wam._frame_vec(t - h) for t, h in zip(np.asarray(targets_world, np.float64), hand)])
    straight = np.c_[clip_move(np.c_[straight, np.full(len(states), grip)].astype(np.float32), wam.max_delta)]
    a0 = (torch.as_tensor(straight, device=wam.dev) - wam.a_mean) / wam.a_std
    xyz = a0[:, :3].clone().requires_grad_(True)
    g = a0[:, 3:].detach()
    target = torch.as_tensor(np.asarray(targets_world, np.float32), device=wam.dev)
    noise = _obs_noise(wam, len(states), wam.gen)
    opt = torch.optim.Adam([xyz], lr=lr)
    for _ in range(iters):
        opt.zero_grad()
        pred = predict_next_state(wam, states, torch.cat([xyz, g], 1), steps, noise)[:, :3]
        loss = ((pred - target) ** 2).sum(1).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        a = torch.cat([xyz, g], 1) * wam.a_std + wam.a_mean
        moves = clip_move(a.cpu().numpy(), wam.max_delta)
        a_n = (torch.as_tensor(moves, device=wam.dev) - wam.a_mean) / wam.a_std
        pred = predict_next_state(wam, states, a_n, steps, noise)[:, :3].cpu().numpy()
    return moves, pred, straight


@torch.no_grad()
def project(wam: MetaWorldWAM, states, moves, strength: float, mode: str = "sdedit", steps: int = 10,
            unconditional: bool = False) -> np.ndarray:
    """Commanded moves (N, 4) pulled toward the WAM policy's moves at these states (see the module docstring).
    ``unconditional``: the policy without the instruction (zeroed, as in training's text dropout): a task-agnostic
    motor prior, which cannot pull the command toward a training task's motion."""
    assert mode in ("sdedit", "invert"), mode
    moves = np.stack([wam.env_action(m) for m in np.asarray(moves, np.float32).reshape(len(states), -1)])
    if strength <= 0 or not len(states):
        return moves
    hist, past, st, text = wam._batch(states)
    if unconditional:
        text = torch.zeros_like(text)
    cond = (text, hist, past, st)
    B, T = len(states), len(wam.ab)
    k = int(round(min(1.0, strength) * (T - 1)))
    z, s = _obs_noise(wam, B, wam.gen)                          # the observation stays pure noise (policy mode)
    t_obs = torch.full((B,), T - 1, device=wam.dev, dtype=torch.long)
    a = (torch.as_tensor(moves, device=wam.dev) - wam.a_mean) / wam.a_std
    n = max(2, int(round(steps * k / (T - 1))) + 1)
    up = torch.linspace(0, k, n, device=wam.dev).round().long()
    if mode == "sdedit":
        eps = torch.randn(a.shape, device=wam.dev, generator=wam.gen)
        a = wam.ab[k].sqrt() * a + (1 - wam.ab[k]).sqrt() * eps
    else:                                                      # DDIM inversion: 0 -> k along the policy's flow
        for i in range(n - 1):
            t, t_next = up[i], up[i + 1]
            _, va, _, _ = _forward(wam, z, a, s, t_obs, t.expand(B), cond)
            a_t = wam.ab[t]
            x0, e = a_t.sqrt() * a - (1 - a_t).sqrt() * va, (1 - a_t).sqrt() * a + a_t.sqrt() * va
            a = wam.ab[t_next].sqrt() * x0 + (1 - wam.ab[t_next]).sqrt() * e
    down = up.flip(0)
    for i in range(n - 1):
        t, t_prev = down[i], down[i + 1]
        _, va, _, _ = _forward(wam, z, a, s, t_obs, t.expand(B), cond)
        a_prev = wam.ab[t_prev] if t_prev > 0 else torch.ones((), device=wam.dev)
        a, _, _ = _ddim(a, va, wam.ab[t], a_prev)
    out = clip_move((a * wam.a_std + wam.a_mean).cpu().numpy(), wam.max_delta)
    out[:, 3] = np.where(out[:, 3] >= 0, 1.0, -1.0)
    return out.astype(np.float32)
