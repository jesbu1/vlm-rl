"""Steering Flex-π's action chunks to a commanded end-effector position (pure numpy / torch, no Flex-π import).

The VLM commands a hand displacement (or target position) and optionally the gripper; Flex-π fills in the rest of the
action chunk (rotations, the exact path) while the chunk is pulled onto the command. Flex-π samples a chunk of ``H``
LIBERO actions by flow matching (``x_s = (1 - s) x0 + s eps``, velocity ``v = eps - x0``, Euler steps from ``s = 1``
to 0); every step's clean estimate ``x0 = x - s v`` can be edited before the step is taken:

* ``project`` (inpainting): shift the xyz of the first ``n`` actions (the least-squares change, uniform within each
  segment of ``seg`` steps) so the move is covered at a constant pace segment by segment, and set the gripper
  channel; the rotations and the path's shape within a segment stay the model's. The last estimate is projected
  exactly. Per-segment rather than whole-chunk sums matter: execution runs one segment before re-steering, and with
  only the total constrained the model's own motion dominates the executed prefix (it then drifts toward its own
  goal instead of the command).
* ``guide``: gradient steps on the noisy chunk that lower the displacement error of its clean estimate, through the
  model (``velocity`` with autograd); no hard constraint, so the result stays closer to the model's own chunk.
* ``sdedit``: start from a straight-line chunk toward the target (zero rotation, the commanded gripper), noised to
  ``strength`` of the schedule, and denoise it with the model; ``sdedit_project`` also projects every estimate.
* ``trust``: ``project`` onto a ball of ``radius`` around the command instead of the command itself: where Flex-π's
  own chunk already ends within ``radius`` of it, its endpoint is kept (it may know better where exactly to grasp).
* ``policy``: Flex-π's own chunk (no steering), the reference for what the model would do anyway.

Displacements use a linear model of LIBERO's OSC_POSE controller fitted on the LIBERO demonstrations: the hand moves
about ``GAIN`` metres per step per unit of xyz action. It is rough (median error 1.7 cm over 8 steps of 4.5 cm), so
execution re-steers every segment on the remaining displacement (``vlmrl.flexpi.libero_sim.Mover``).

Units: env actions are LIBERO's 7-D (xyz and axis-angle deltas, nominally in [-1, 1]; gripper -1 open, +1 close);
positions and displacements are metres in the robot's world frame (``robot0_eef_pos``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import torch

GAIN = np.array([0.0103, 0.0105, 0.0081])   # m of hand motion per step per unit xyz action (LIBERO demos, n = 1..16)
SPEED = 0.006                              # m / step: a bit above the demos' median hand speed (0.57 cm / step)
METHODS = ("policy", "project", "trust", "guide", "sdedit", "sdedit_project", "straight",
           "wam", "wam2d", "wampolicy", "wamtrust", "wamproject",   # wam*: the native-chunk WAM (vlmrl.wam.native_wam)
           "wamflow", "wamflowsoft", "wamflowhold")


@dataclass
class ActionCodec:
    """The affine map between Flex-π's normalized action channels and LIBERO's 7-D env actions.
    ``mean`` / ``std``: the 7 raw channels' z-score statistics; ``channels``: where they sit in the model's action
    vector (the rest are padding). The model's raw gripper is the dataset's (1 open, 0 close); the env's is -1 open,
    +1 close."""
    mean: np.ndarray
    std: np.ndarray
    channels: Sequence[int]

    def _t(self, like: torch.Tensor):
        f = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=like.device, dtype=torch.float32)
        return f(self.mean), f(self.std), torch.as_tensor(list(self.channels), device=like.device)

    def to_env(self, z: torch.Tensor) -> torch.Tensor:
        """[..., D] normalized model actions -> [..., 7] env actions (float32)."""
        mean, std, ch = self._t(z)
        raw = z.float()[..., ch] * std + mean
        return torch.cat([raw[..., :6], 1.0 - 2.0 * raw[..., 6:7]], -1)

    def from_env(self, a: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        """[..., 7] env actions -> normalized model actions; the padding channels are taken from ``like``."""
        mean, std, ch = self._t(like)
        raw = torch.cat([a[..., :6], (1.0 - a[..., 6:7]) / 2.0], -1)
        out = like.float().clone()
        out[..., ch] = (raw - mean) / std
        return out.to(like.dtype)


def steps_for(dist: np.ndarray | float, speed: float = SPEED, horizon: int = 32, min_steps: int = 4) -> np.ndarray:
    """How many steps a move of ``dist`` metres should take: ``dist / speed``, within [min_steps, horizon]."""
    return np.clip(np.ceil(np.asarray(dist, np.float64) / speed), min_steps, horizon).astype(int)


def _prefix_mask(n, H, like: torch.Tensor) -> torch.Tensor:
    n = torch.as_tensor(np.asarray(n).reshape(-1), device=like.device)
    return (torch.arange(H, device=like.device)[None] < n[:, None]).float()       # [B, H]


def segments(n, H: int, seg: int | None, like: torch.Tensor) -> torch.Tensor:
    """[B, S, H] 0/1 masks: segment j holds steps [j * seg, (j + 1) * seg) of the first ``n`` (one segment if
    ``seg`` is None)."""
    seg = seg or H
    n = torch.as_tensor(np.asarray(n).reshape(-1), device=like.device)
    t = torch.arange(H, device=like.device)[None, None]
    j = torch.arange(-(-H // seg), device=like.device)[None, :, None]
    return ((t >= j * seg) & (t < (j + 1) * seg) & (t < n[:, None, None])).float()


def segment_targets(disp, n, H: int, seg: int | None, gain, like: torch.Tensor):
    """Segment masks [B, S, H] and each segment's share of the move in summed xyz actions [B, S, 3]: the move is
    covered at a constant pace, segment by segment."""
    M = segments(n, H, seg, like)
    B = M.shape[0]
    total = torch.as_tensor(np.asarray(disp, np.float32).reshape(B, 3) / np.asarray(gain, np.float32), device=like.device)
    frac = M.sum(-1) / M.sum((1, 2)).clamp(min=1.0)[:, None]
    return M, frac[..., None] * total[:, None, :]


def project_env(a: torch.Tensor, disp, n, gain=GAIN, grip=None, limit: float = 1.0, iters: int = 4,
                seg: int | None = None) -> torch.Tensor:
    """Env-action chunks [B, H, 7] whose first ``n`` xyz actions cover ``disp`` (via ``gain``) at a constant pace per
    segment of ``seg`` steps (each segment's sum is its share of the move; None = one segment): the least-squares
    change, a uniform shift per segment, redistributed over the unsaturated entries when clipping at ``limit``.
    Rotations are untouched; ``grip`` (B,) or None sets the gripper."""
    a = a.float().clone()
    B, H, _ = a.shape
    M, target = segment_targets(disp, n, H, seg, gain, a)
    active = M.sum(1)[..., None] > 0                                              # [B, H, 1]
    for _ in range(iters):
        xyz = a[..., :3]
        r = target - torch.einsum("bsh,bhc->bsc", M, xyz)                          # [B, S, 3]
        rh = torch.einsum("bsh,bsc->bhc", M, r)                                   # each step's segment residual
        free = (active & ((xyz.abs() < limit) | (xyz.sign() * rh < 0))).float()
        cnt = torch.einsum("bsh,bhc->bsc", M, free).clamp(min=1.0)
        xyz = xyz + free * torch.einsum("bsh,bsc->bhc", M, r / cnt)
        a[..., :3] = xyz.clamp(-limit, limit)
    if grip is not None:
        g = torch.as_tensor(np.asarray(grip, np.float32).reshape(B), device=a.device)
        a[..., 6] = g[:, None]
    return a


def segment_error(a: torch.Tensor, disp, n, gain=GAIN, seg: int | None = None) -> torch.Tensor:
    """[B, S, 3] per-segment displacement errors (m) of env-action chunks against a constant-pace move."""
    M, target = segment_targets(disp, n, a.shape[1], seg, gain, a)
    return (torch.einsum("bsh,bhc->bsc", M, a[..., :3]) - target) * torch.as_tensor(np.asarray(gain, np.float32),
                                                                                       device=a.device)


def straight_env(disp, n, horizon: int, gain=GAIN, grip=None, limit: float = 1.0) -> np.ndarray:
    """Straight-line chunks [B, H, 7]: constant xyz over the first ``n`` steps covering ``disp`` (then zero), no
    rotation, the gripper ``grip`` (default -1, open)."""
    disp = np.asarray(disp, np.float64).reshape(-1, 3)
    n = np.broadcast_to(np.asarray(n), (len(disp),))
    a = np.zeros((len(disp), horizon, 7), np.float32)
    for b in range(len(disp)):
        a[b, :n[b], :3] = np.clip(disp[b] / np.asarray(gain) / n[b], -limit, limit)
    a[..., 6] = -1.0 if grip is None else np.asarray(grip, np.float32).reshape(-1, 1)
    return a


def displacement(a: torch.Tensor, n, gain=GAIN) -> torch.Tensor:
    """Predicted hand displacement [B, 3] (m) of the first ``n`` steps of env-action chunks [B, H, 7]."""
    m = _prefix_mask(n, a.shape[1], a)[..., None]
    return (a[..., :3] * m).sum(1) * torch.as_tensor(np.asarray(gain, np.float32), device=a.device)


@dataclass
class Steer:
    """What to steer a batch of chunks toward: ``disp`` [B, 3] (m) over the first ``n`` [B] steps, at a constant pace
    per segment of ``seg`` steps (the executed prefix between re-plans should be a segment); ``grip`` [B] (env units)
    or None (the model's gripper), the ``method`` (``METHODS``), SDEdit ``strength`` in (0, 1] and guidance."""
    disp: np.ndarray
    n: np.ndarray
    grip: np.ndarray | None = None
    method: str = "project"
    strength: float = 0.5
    guide_iters: int = 4
    guide_lr: float = 1.0
    seg: int | None = 8
    radius: float = 0.03
    gain: np.ndarray = field(default_factory=lambda: GAIN.copy())

    def __post_init__(self):
        assert self.method in METHODS, self.method

    def rows(self, idx) -> "Steer":
        """The same steering for a subset of the rows."""
        import dataclasses
        return dataclasses.replace(self, disp=np.asarray(self.disp)[idx], n=np.asarray(self.n)[idx],
                                   grip=None if self.grip is None else np.asarray(self.grip)[idx])


def sample_chunks(velocity: Callable[[torch.Tensor, float], torch.Tensor], codec: ActionCodec, noise: torch.Tensor,
                  sigmas: Sequence[float], steer: Steer | None = None) -> torch.Tensor:
    """Flow-matching Euler sampler over normalized chunks [B, H, D] from ``noise`` (s = 1), with ``steer`` applied to
    each step's clean estimate. ``velocity(x, s)`` is the model's velocity (with autograd when ``method="guide"``).
    Returns normalized chunks."""
    method = "policy" if steer is None else steer.method
    B, H, _ = noise.shape
    x = noise
    sig = [float(s) for s in sigmas]
    start = 0
    if method in ("sdedit", "sdedit_project"):
        start = int(np.argmin([abs(s - steer.strength) for s in sig[:-1]]))
        z0 = codec.from_env(torch.as_tensor(straight_env(steer.disp, steer.n, H, steer.gain, steer.grip),
                                            device=noise.device), like=torch.zeros_like(noise))   # padding = 0
        x = ((1 - sig[start]) * z0.float() + sig[start] * noise.float()).to(noise.dtype)
    for i in range(start, len(sig) - 1):
        s, s1 = sig[i], sig[i + 1]
        if method == "guide":
            x = _guide(velocity, codec, x, s, steer)
        with torch.no_grad():
            v = velocity(x, s).float()
        x0, eps = x.float() - s * v, x.float() + (1 - s) * v
        if method in ("project", "sdedit_project", "trust"):
            a = codec.to_env(x0)
            disp = trust_target(a, steer) if method == "trust" else steer.disp
            x0 = codec.from_env(project_env(a, disp, steer.n, steer.gain, steer.grip, seg=steer.seg), like=x0)
        elif method != "policy" and steer.grip is not None:
            a = codec.to_env(x0)
            a[..., 6] = torch.as_tensor(np.asarray(steer.grip, np.float32), device=a.device)[:, None]
            x0 = codec.from_env(a, like=x0)
        x = ((1 - s1) * x0 + s1 * eps).to(noise.dtype)
    return x


def trust_target(a: torch.Tensor, steer: Steer) -> np.ndarray:
    """The displacement nearest the chunk's own (over its first ``n`` steps) within ``steer.radius`` of the command."""
    own = displacement(a, steer.n, steer.gain).cpu().numpy()
    cmd = np.asarray(steer.disp, np.float64).reshape(own.shape)
    d = own - cmd
    norm = np.linalg.norm(d, axis=1, keepdims=True)
    return cmd + d * np.minimum(1.0, steer.radius / np.maximum(norm, 1e-9))


def _guide(velocity, codec, x, s, steer: Steer):
    """Gradient steps on the noisy chunk ``x`` lowering the squared displacement error of its clean estimate,
    differentiated through the model. Polyak step sizes (``guide_lr * loss / |grad|^2`` per chunk): with
    ``guide_lr = 1`` each step about halves the error when the estimate moves with ``x``."""
    for _ in range(steer.guide_iters):
        xg = x.detach().float().requires_grad_(True)
        with torch.enable_grad():
            v = velocity(xg.to(x.dtype), s).float()
            a = codec.to_env(xg - s * v)
            loss = 0.5 * (segment_error(a, steer.disp, steer.n, steer.gain, steer.seg) ** 2).sum((1, 2))   # [B]
            g, = torch.autograd.grad(loss.sum(), xg)
        eta = steer.guide_lr * loss / (g.flatten(1) ** 2).sum(1).clamp(min=1e-12)
        x = (xg - eta[:, None, None] * g).detach().to(x.dtype)
    return x
