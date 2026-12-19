"""OPTIMIST-style value experts on a frozen native-chunk WAM: a state value V(s) and a future-conditioned Q(s, future)
read from the WAM's own features, trained with implicit Q-learning on real (and imagined) futures.

After OPTIMIST (Sobol Mark et al., github.com/MaxSobolMark/Optimist, Apache-2.0; ``src/optimist/value_functions/
value_function.py``): two value readouts of one backbone, V from the observation history and Q from the history plus a
future video (no action input there), trained with IQL instead of Monte Carlo regression (nearby frames of an episode
have nearly the same Monte Carlo target, so regression on them overfits),

    Q loss = (Q(s, f) - stopgrad(r + gamma ** H * (1 - done) * V(s'))) ** 2
    V loss = |tau - 1[Qbar(s, f) < V(s)]| * (Qbar(s, f) - V(s)) ** 2,       Qbar a Polyak copy of the Q head,

expectile tau = 0.7, gamma = 0.99 per native step (H = 16: a chunk), target decay 0.995. The losses are reimplemented
here (a few lines); no OPTIMIST code is copied.

**Readouts** (``readout_v`` / ``readout_w``): the WAM (``WAMDiT``) is run once per readout and its final normalized
tokens pooled into [state token, mean agentview patches, mean wrist patches, mean action tokens] (4 x d_model):

* V(s): the policy-mode input, the next observation and the chunk at maximum noise (one fixed noise draw, so a readout
  is a function of the observation): the observation (both cameras), the frame a chunk before, the previous chunk,
  the 14-D state, the instruction;
* Q(s, f): V's readout of s, concatenated with the world-mode readout of the transition: the same context plus the
  clean next observation (frames and state, t_obs = 0) a chunk later, and the chunk itself. Unlike OPTIMIST's Q, the
  chunk is an input: the WAM's world mode was only ever trained with its chunk given, so a chunk-free readout would be
  out of distribution for the frozen trunk; the chunk is known both in the simulator and in imagination.

The trunk stays frozen; only the heads (MLPs; V, an ensemble of Q heads with Polyak targets) are trained, on readouts
precomputed once (``scripts/wam_value_experts.py``). ``ValueScorer`` scores ``NativeWAM`` states (``v``) and
transitions (``q``: e.g. the last imagined chunk of a move, ``vlmrl.wam.native_wam.NativeLiberoWAM(scorer=...)``).
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn

GAMMA = 0.99                  # per native step (20 Hz)
EXPECTILE = 0.7
TARGET_DECAY = 0.995


# ----------------------------------------------------------------------------- readouts of the frozen WAM

def _fixed_noise(model, B: int, dev, seed: int = 0):
    cfg = model.cfg
    key = (B, str(dev), seed)
    cache = getattr(model, "_readout_noise", None)
    if cache is None or cache[0] != key:
        g = torch.Generator(device=dev).manual_seed(seed)
        cams = (cfg.cameras,) if cfg.cameras > 1 else ()
        z = torch.randn((1, *cams, cfg.latent_channels, cfg.latent_size, cfg.latent_size), device=dev, generator=g)
        s = torch.randn((1, cfg.state_dim), device=dev, generator=g)
        a = torch.randn((1, cfg.chunk, cfg.action_dim), device=dev, generator=g)
        model._readout_noise = cache = (key, (z.expand(B, *z.shape[1:]), s.expand(B, -1), a.expand(B, -1, -1)))
    return cache[1]


def pool(model, x: torch.Tensor) -> torch.Tensor:
    """[B, tokens, d] final tokens -> [B, (M + 2) d]: per camera the mean of its patches, the mean action token, the
    state token."""
    cfg = model.cfg
    n = model.grid ** 2
    M = max(1, cfg.cameras)
    L = cfg.chunk
    parts = [x[:, m * n:(m + 1) * n].mean(1) for m in range(M)]
    parts += [x[:, M * n:M * n + L].mean(1), x[:, M * n + L]]
    return torch.cat(parts, 1)


@torch.no_grad()
def readout_v(model, hist, past, state, text) -> torch.Tensor:
    """V's readout (normalized inputs as ``NativeWAM._batch`` builds them: hist [B, K, M, C, h, w], past
    [B, 1, L, 7], state [B, 14], text [B, T]) -> [B, F] float32."""
    B, dev = hist.shape[0], hist.device
    z, s, a = _fixed_noise(model, B, dev)
    T = torch.full((B,), model.cfg.num_timesteps - 1, device=dev, dtype=torch.long)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        x = model(z, a, s, T, T, text, hist, past, state, features=True)
    return pool(model, x.float())


@torch.no_grad()
def readout_w(model, hist, past, state, text, z_next, s_next, act) -> torch.Tensor:
    """The world-mode readout of a transition: the context, the clean next observation (z_next [B, M, C, h, w]
    normalized latents, s_next [B, 14] normalized state) at t_obs = 0 and the chunk (act [B, L, 7] normalized) at
    t_act = 0 -> [B, F] float32."""
    B, dev = hist.shape[0], hist.device
    t0 = torch.zeros(B, device=dev, dtype=torch.long)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        x = model(z_next, act, s_next, t0, t0, text, hist, past, state, features=True)
    return pool(model, x.float())


# ----------------------------------------------------------------------------- heads

class Head(nn.Module):
    def __init__(self, i: int, h: int = 512, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(i), nn.Linear(i, h), nn.GELU(), nn.Dropout(dropout), nn.Linear(h, h),
                                 nn.GELU(), nn.Linear(h, 1))

    def forward(self, x):
        return torch.sigmoid(self.net(x).squeeze(-1))      # values in [0, 1]: discounted success


class ValueExperts(nn.Module):
    """V(fv) and an ensemble of ``n_q`` Q heads on [fv, fw], each with a Polyak target copy."""

    def __init__(self, feat_dim: int, hidden: int = 512, n_q: int = 5, dropout: float = 0.1):
        super().__init__()
        self.feat_dim, self.hidden, self.n_q, self.dropout = feat_dim, hidden, n_q, dropout
        self.v = Head(feat_dim, hidden, dropout)
        self.q = nn.ModuleList([Head(2 * feat_dim, hidden, dropout) for _ in range(n_q)])
        self.q_target = copy.deepcopy(self.q).requires_grad_(False)

    def V(self, fv):
        return self.v(fv)

    def Q(self, fv, fw, target: bool = False):
        x = torch.cat([fv, fw], -1)
        return torch.stack([h(x) for h in (self.q_target if target else self.q)])     # [E, B]

    @torch.no_grad()
    def polyak(self, decay: float = TARGET_DECAY):
        for t, o in zip(self.q_target.parameters(), self.q.parameters()):
            t.mul_(decay).add_(o.detach(), alpha=1.0 - decay)

    def config(self) -> dict:
        return {"feat_dim": self.feat_dim, "hidden": self.hidden, "n_q": self.n_q, "dropout": self.dropout}


def iql_loss(net: ValueExperts, fv, fw, fv_next, reward, done, disc, v_mask, weight, head_w=None,
             expectile: float = EXPECTILE):
    """IQL on a batch of transitions (see the module docstring). ``disc`` = gamma ** steps to the successor (per row),
    ``v_mask`` the rows whose V(s) regresses to Qbar (real futures only: an imagined future must not move a real
    state's value), ``weight`` per-row weights (upsampling), ``head_w`` [E, B] per-head bootstrap weights."""
    q = net.Q(fv, fw)                                                       # [E, B]
    with torch.no_grad():
        y = reward + disc * (1.0 - done) * net.V(fv_next)
        qbar = net.Q(fv, fw, target=True).mean(0)
    w = weight[None] * (head_w if head_w is not None else 1.0)
    q_loss = (w * (q - y[None]) ** 2).sum() / w.sum().clamp_min(1.0)
    v = net.V(fv)
    gap = qbar - v
    wv = weight * v_mask
    v_loss = (wv * torch.where(gap > 0, expectile, 1.0 - expectile) * gap ** 2).sum() / wv.sum().clamp_min(1.0)
    return q_loss + v_loss, {"q_loss": q_loss.item(), "v_loss": v_loss.item(), "q_mean": q.mean().item(),
                             "v_mean": v.mean().item(), "y_mean": y.mean().item()}


def save_experts(path: str, net: ValueExperts, meta: dict):
    torch.save({"config": net.config(), "state": net.state_dict(), "meta": meta}, path)


def load_experts(path: str, device=None) -> tuple[ValueExperts, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = ValueExperts(**ck["config"])
    net.load_state_dict(ck["state"])
    return net.to(device or "cpu").eval().requires_grad_(False), ck.get("meta", {})


# ----------------------------------------------------------------------------- scoring NativeWAM states

class ValueScorer:
    """The value experts over a ``vlmrl.wam.native_wam.NativeWAM``'s episode states. ``v(states)``: V of each state;
    ``q(pre, nxt, chunks)``: Q of each transition (pre-chunk state, the state after it, the chunk (N, H, 7) raw):
    the ensemble's mean and standard deviation."""

    def __init__(self, path: str, wam, batch: int = 256):
        self.wam, self.bs = wam, batch
        self.net, self.meta = load_experts(path, wam.dev)

    def _fv(self, states):
        hist, past, st, text = self.wam._batch(states)
        return readout_v(self.wam.model, hist, past, st, text)

    def _fw(self, pre, nxt, chunks):
        w = self.wam
        hist, past, st, text = w._batch(pre)
        z1 = torch.stack([s["z"][-1] for s in nxt])
        s1 = torch.nan_to_num((torch.as_tensor(np.stack([s["state"] for s in nxt]), device=w.dev) - w.s_mean) / w.s_std)
        a = (torch.as_tensor(np.asarray(chunks, np.float32), device=w.dev) - w.a_mean) / w.a_std
        return readout_w(w.model, hist, past, st, text, z1, s1, a)

    @torch.no_grad()
    def v(self, states) -> np.ndarray:
        out = [self.net.V(self._fv(states[i:i + self.bs])).cpu().numpy() for i in range(0, len(states), self.bs)]
        return np.concatenate(out) if out else np.zeros(0)

    @torch.no_grad()
    def q(self, pre, nxt, chunks) -> tuple[np.ndarray, np.ndarray]:
        mu, sd = [], []
        chunks = np.asarray(chunks, np.float32)
        for i in range(0, len(pre), self.bs):
            sl = slice(i, i + self.bs)
            qs = self.net.Q(self._fv(pre[sl]), self._fw(pre[sl], nxt[sl], chunks[sl]))
            mu.append(qs.mean(0).cpu().numpy())
            sd.append(qs.std(0, unbiased=False).cpu().numpy())
        return (np.concatenate(mu), np.concatenate(sd)) if mu else (np.zeros(0), np.zeros(0))


def last_chunks(start_states: list, trace: list) -> tuple[list, list, list]:
    """From ``imagine_moves``' ``trace`` (per chunk call: state indices, chunks, next states), each state's last
    transition: (the state before its last chunk, the state after it, that chunk)."""
    n = len(start_states)
    cur, pre, nxt, ch = list(start_states), [None] * n, [None] * n, [None] * n
    for live, chunks, after in trace:
        for k, i in enumerate(live):
            pre[i], nxt[i], ch[i] = cur[i], after[k], chunks[k]
            cur[i] = after[k]
    return pre, nxt, ch
