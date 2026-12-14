"""A small world-action model (WAM) for turn-level Metaworld, after Cosmo (github.com/Mandred009/Cosmo_Small_WAM).

Two stages, as in Cosmo:

* ``VAE``: a convolutional VAE, 224x224 RGB frame -> ``latent_channels`` x 28 x 28 (``vae_depth=3``: 8x downsampling).
  The WAM works on its mean latents.
* ``WAMDiT``: one diffusion transformer (DiT blocks with adaLN-Zero) that denoises, at once,

      the next frame's latent        [B, C, H, W]
      the next low-dim state         [B, S]      hand xyz (cm), gripper opening, object offset (cm)
      the move from this frame       [B, A]      dx, dy, dz (cm, camera frame), grip

  with *separate* diffusion timesteps for the observation (frame + state) and the action (UWM-style), so one network is

      a world model   action clean (t_act = 0)          -> samples the next frame and state
      a policy        observation at maximum noise       -> samples the move

  plus a success head (the logit that the next observation is a success), read from the state token.

Tokens: frame patches (the noisy next latent, the encoded history and the current latent stacked as channels), one
action token, one state token. Conditioning (summed into one vector that sets every block's scale / shift / gate):
both timesteps, the instruction embedding, the previous move(s), the current state and the history-noise level.

Changes from Cosmo (see docs/wam.md): one turn-level step per call instead of 8-frame / 8-action chunks (the VLM sends
one move per turn and the WAM must answer it), a short history (2 frames: the moves are waypoints the hand stops at),
the current frame always fed uncompressed, a state vector with the task object's offset (the ML benchmarks expose it),
a success head, and PyTorch's fused attention.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class VAEConfig:
    image_size: int = 224
    latent_channels: int = 8
    depth: int = 3            # downsampling levels: 224 / 2**3 = 28
    width: int = 64           # channels added per level (64, 128, 192)
    res_blocks: int = 1


@dataclass
class WAMConfig:
    latent_channels: int = 8
    latent_size: int = 28
    patch: int = 2
    d_model: int = 512
    heads: int = 8
    depth: int = 8
    dropout: float = 0.0
    history: int = 2           # K frames (current included); K - 1 previous moves (at least 1)
    state_dim: int = 7         # hand xyz (cm), gripper opening, object offset xyz (cm) [, goal offset xyz]
    action_dim: int = 4
    text_dim: int = 384
    num_timesteps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02
    target_dim: int = 0        # > 0: the move can be conditioned on a target (offset xyz / 10 cm, grip, present flag)
    value_head: bool = False   # also predict the next observation's value (discounted moves to success), as a second
                               # channel of the success head's output

    @property
    def n_past(self) -> int:
        return max(1, self.history - 1)


# ----------------------------------------------------------------------------- VAE (Cosmo's vae_model.py)

class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.block = nn.Sequential(nn.SiLU(), nn.Conv2d(ch, ch, 3, padding=1), nn.SiLU(), nn.Conv2d(ch, ch, 3, padding=1))

    def forward(self, x):
        return x + self.block(x)


class VAE(nn.Module):
    """Strided-conv encoder / transposed-conv decoder; images in [0, 1], [B, 3, H, W]."""

    def __init__(self, cfg: VAEConfig):
        super().__init__()
        self.cfg = cfg
        w, d = cfg.width, cfg.depth
        enc, ch = [nn.Conv2d(3, w, 3, stride=2, padding=1), nn.SiLU()], w
        enc += [ResBlock(ch) for _ in range(cfg.res_blocks)]
        for _ in range(d - 1):
            enc += [nn.Conv2d(ch, ch + w, 3, stride=2, padding=1), nn.SiLU()]
            ch += w
            enc += [ResBlock(ch) for _ in range(cfg.res_blocks)]
        self.encoder = nn.Sequential(*enc)
        self.mean = nn.Conv2d(ch, cfg.latent_channels, 1)
        self.log_var = nn.Conv2d(ch, cfg.latent_channels, 1)
        dec = [nn.Conv2d(cfg.latent_channels, ch, 1), nn.SiLU()]
        for i in range(d - 1, -1, -1):
            dec += [ResBlock(ch) for _ in range(cfg.res_blocks)]
            nxt = w * i if i > 0 else 3
            dec += [nn.ConvTranspose2d(ch, nxt, 3, stride=2, padding=1, output_padding=1)]
            if i > 0:
                dec.append(nn.SiLU())
            ch = nxt
        self.decoder = nn.Sequential(*dec)

    def encode(self, x):
        h = self.encoder(x * 2 - 1)
        return self.mean(h), self.log_var(h).clamp(-30, 20)

    def decode(self, z):
        return (self.decoder(z) + 1) / 2          # [0, 1] (clamp when converting to pixels)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        return self.decode(z), mu, logvar

    @staticmethod
    def kl(mu, logvar):
        return (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).flatten(1).sum(1).mean()


# ----------------------------------------------------------------------------- DiT (Cosmo's wam.py)

class TimeEmbedding(nn.Module):
    """Sinusoidal features of a (diffusion) timestep, then an MLP."""

    def __init__(self, d: int, freq_dim: int = 256):
        super().__init__()
        half = freq_dim // 2
        self.register_buffer("freqs", torch.exp(-math.log(10000.0) * torch.arange(half) / half), persistent=False)
        self.mlp = nn.Sequential(nn.Linear(freq_dim, d), nn.SiLU(), nn.Linear(d, d))

    def forward(self, t):
        a = t.float()[:, None] * self.freqs[None]
        return self.mlp(torch.cat([a.cos(), a.sin()], -1))


def mlp(i: int, d: int) -> nn.Module:
    return nn.Sequential(nn.Linear(i, d), nn.SiLU(), nn.Linear(d, d))


def sincos_2d(n: int, d: int) -> torch.Tensor:
    """Fixed 2-D sin-cos position embedding of an n x n grid: [n*n, d]."""
    q = d // 4
    freqs = torch.exp(-math.log(10000.0) * torch.arange(q) / q)
    ys, xs = torch.meshgrid(torch.arange(n).float(), torch.arange(n).float(), indexing="ij")
    parts = [f(c.flatten()[:, None] * freqs[None]) for c in (ys, xs) for f in (torch.sin, torch.cos)]
    pe = torch.cat(parts, 1)
    return F.pad(pe, (0, d - pe.shape[1]))


class Block(nn.Module):
    """Transformer block with adaLN-Zero: the conditioning sets scale, shift and gate of attention and MLP; the gates
    start at zero, so every block starts as the identity."""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def attn(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        return self.proj(o.transpose(1, 2).reshape(B, N, D))

    def forward(self, x, c):
        s1, b1, g1, s2, b2, g2 = self.ada(c).unsqueeze(1).chunk(6, -1)
        x = x + g1 * self.attn(self.norm1(x) * (1 + s1) + b1)
        return x + g2 * self.ffn(self.norm2(x) * (1 + s2) + b2)


class WAMDiT(nn.Module):
    def __init__(self, cfg: WAMConfig):
        super().__init__()
        self.cfg = cfg
        C, K, d, p = cfg.latent_channels, cfg.history, cfg.d_model, cfg.patch
        assert cfg.latent_size % p == 0
        self.grid = cfg.latent_size // p
        # history: K latents -> one C-channel map (1x1 convs, as Cosmo's HistoryEncoder)
        self.hist = nn.Sequential(nn.Conv2d(K * C, K * C, 1), nn.SiLU(), nn.Conv2d(K * C, C, 1))
        self.patch_in = nn.Conv2d(3 * C, d, p, stride=p)      # [noisy next | history | current] as channels
        self.register_buffer("pos", sincos_2d(self.grid, d)[None], persistent=False)
        self.action_in, self.state_in = nn.Linear(cfg.action_dim, d), nn.Linear(cfg.state_dim, d)
        self.type_emb = nn.Parameter(torch.randn(2, d) * 0.02)  # action token, state token
        self.t_obs, self.t_act, self.t_hist = TimeEmbedding(d), TimeEmbedding(d), TimeEmbedding(d)
        self.text = mlp(cfg.text_dim, d)
        self.past = mlp(cfg.n_past * cfg.action_dim, d)
        self.cur_state = mlp(cfg.state_dim, d)
        self.target = mlp(cfg.target_dim, d) if cfg.target_dim else None
        self.blocks = nn.ModuleList([Block(d, cfg.heads, cfg.dropout) for _ in range(cfg.depth)])
        self.norm = nn.LayerNorm(d)
        self.frame_out = nn.Linear(d, p * p * C)
        self.action_out, self.state_out = nn.Linear(d, cfg.action_dim), nn.Linear(d, cfg.state_dim)
        self.success_out = nn.Linear(d, 2 if cfg.value_head else 1)

    def forward(self, z, a, s, t_obs, t_act, text, history, past, state, hist_level=None, target=None):
        """One denoising step. z: noisy next latent [B,C,H,W]; a: noisy move [B,A]; s: noisy next state [B,S];
        t_obs / t_act: [B] timesteps; text [B,T]; history [B,K,C,H,W] (last = current frame); past [B,P,A];
        state [B,S]; hist_level [B] noise std added to the history (training augmentation; None = 0); target
        [B, target_dim] (models with ``target_dim``; None = no target, all zeros).
        Returns v-predictions (frame, move, state) and the success logit [B] ([B, 2]: success, value logits, for models
        with ``value_head``)."""
        B, C, H, W = z.shape
        p = self.cfg.patch
        x = self.patch_in(torch.cat([z, self.hist(history.flatten(1, 2)), history[:, -1]], 1))
        x = x.flatten(2).transpose(1, 2) + self.pos
        x = torch.cat([x, (self.action_in(a) + self.type_emb[0])[:, None], (self.state_in(s) + self.type_emb[1])[:, None]], 1)
        lvl = hist_level if hist_level is not None else torch.zeros(B, device=z.device)
        c = (self.t_obs(t_obs) + self.t_act(t_act) + self.text(text) + self.past(past.flatten(1))
             + self.cur_state(state) + self.t_hist(lvl * 1000))
        if self.target is not None:
            c = c + self.target(target if target is not None else torch.zeros(B, self.cfg.target_dim, device=z.device))
        for blk in self.blocks:
            x = blk(x, c)
        x = self.norm(x)
        n = self.grid * self.grid
        g = self.grid
        fz = self.frame_out(x[:, :n]).view(B, g, g, p, p, C).permute(0, 5, 1, 3, 2, 4).reshape(B, C, H, W)
        head = self.success_out(x[:, n + 1])
        return fz, self.action_out(x[:, n]), self.state_out(x[:, n + 1]), head if self.cfg.value_head else head.squeeze(-1)


# ----------------------------------------------------------------------------- diffusion (v-prediction, DDIM)

def alpha_bars(cfg: WAMConfig, device=None) -> torch.Tensor:
    betas = torch.linspace(cfg.beta_start, cfg.beta_end, cfg.num_timesteps, device=device)
    return torch.cumprod(1 - betas, 0)


def add_noise(x0, t, ab, noise):
    """(noisy sample, v target) at timesteps t."""
    a = ab[t].view(-1, *([1] * (x0.dim() - 1)))
    return a.sqrt() * x0 + (1 - a).sqrt() * noise, a.sqrt() * noise - (1 - a).sqrt() * x0


def _ddim(x, v, a, a_prev):
    x0, eps = a.sqrt() * x - (1 - a).sqrt() * v, (1 - a).sqrt() * x + a.sqrt() * v
    return a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps


@torch.no_grad()
def sample(model: WAMDiT, ab, steps: int, mode: str, text, history, past, state, action=None, generator=None,
           target=None):
    """Deterministic DDIM. ``mode="world"``: ``action`` (normalized) is given clean -> (next latent, next state,
    success logit, None). ``mode="policy"``: the observation stays pure noise -> (None, None, None, move)."""
    assert mode in ("world", "policy")
    B, dev = history.shape[0], history.device
    cfg = model.cfg
    rnd = lambda *shape: torch.randn(shape, device=dev, generator=generator)
    z = rnd(B, cfg.latent_channels, cfg.latent_size, cfg.latent_size)
    s = rnd(B, cfg.state_dim)
    a = action.clone() if mode == "world" else rnd(B, cfg.action_dim)
    T = len(ab)
    ts = torch.linspace(T - 1, 0, steps, device=dev).round().long()
    t_max, t0 = torch.full((B,), T - 1, device=dev, dtype=torch.long), torch.zeros(B, device=dev, dtype=torch.long)
    logit = None
    for i, t in enumerate(ts):
        tb = t.expand(B)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):   # as in training
            out = model(z, a, s, t_max if mode == "policy" else tb, t0 if mode == "world" else tb,
                        text, history, past, state, target=target)
        vz, va, vs, logit = (o.float() for o in out)
        a_t = ab[t]
        a_prev = ab[ts[i + 1]] if i + 1 < steps else torch.ones((), device=dev)
        if mode == "world":
            z, s = _ddim(z, vz, a_t, a_prev), _ddim(s, vs, a_t, a_prev)
        else:
            a = _ddim(a, va, a_t, a_prev)
    if mode == "world":
        return z, s, logit, None
    return None, None, None, a


def config_dict(cfg) -> dict:
    return asdict(cfg)
