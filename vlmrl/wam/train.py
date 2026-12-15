"""Training: the VAE, the latent cache, and the WAM (from scratch or fine-tuned from a checkpoint).

    train_vae(VAETrainConfig(data=[...], out="runs/wam/vae.pt"))
    train_wam(WAMTrainConfig(data=[...], vae="runs/wam/vae.pt", out="runs/wam/ml10", tasks=[...]))
    finetune("runs/wam/ml10/wam.pt", ["new_real_episodes.npz"], out="runs/wam/ml10_ft", steps=5000)

The WAM objective is Cosmo's: v-prediction diffusion on the next frame's latent, the next state and the move, with
independent observation / action timesteps. Each sample is a *world* sample (move clean, t_act = 0: learn the
dynamics of the executed move) or a *policy* sample (observation at maximum noise: learn the expert's move). The
policy target is the scripted expert's clean move (DART: the executed move had noise added), the world model's the move
actually executed. The success head is trained on world samples (the executed move is known).
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from vlmrl.wam.data import EpisodeData, clip_move, latent_path
from vlmrl.wam.model import VAE, VAEConfig, WAMConfig, WAMDiT, add_noise, alpha_bars, sample
from vlmrl.wam.text import DEFAULT_TEXT_MODEL, embed_texts, instruction_table

PAD_ACTION = np.array([0.0, 0.0, 0.0, 1.0], np.float32)   # before the first move: no move, gripper commanded open


def _device(d: str | None) -> torch.device:
    return torch.device(d or ("cuda" if torch.cuda.is_available() else "cpu"))


def _log(path: str | None, rec: dict):
    print(json.dumps(rec), flush=True)
    if path:
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")


# ----------------------------------------------------------------------------- VAE

@dataclass
class VAETrainConfig:
    data: list = field(default_factory=list)      # episode shards
    tasks: list | None = None                     # frames of these task classes only (keep held-out tasks out)
    out: str = "runs/wam/vae.pt"
    vae: VAEConfig = field(default_factory=VAEConfig)
    steps: int = 20000
    batch: int = 32
    lr: float = 2e-4
    beta: float = 1e-6                            # KL weight (MSE is a pixel mean, KL a sum over latents)
    max_frames: int = 100000                      # frames held in memory (a random subset)
    val_frames: int = 512
    log_every: int = 500
    seed: int = 0
    device: str | None = None


def train_vae(cfg: VAETrainConfig) -> str:
    dev = _device(cfg.device)
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    want = {t if t.endswith("-v3") else f"{t}-v3" for t in cfg.tasks} if cfg.tasks else None
    paths = []
    for p in cfg.data:                                  # shards with frames of the wanted tasks
        with np.load(p, allow_pickle=False) as d:
            if want is None or set(d["ep_env_name"]) & want:
                paths.append(p)
    assert paths, "no frames of the requested tasks"
    frames, per = [], max(1, cfg.max_frames // len(paths))
    for p in paths:
        with np.load(p, allow_pickle=False) as d:
            im = d["image"]
            if want is not None:
                im = im[np.isin(d["ep_env_name"][d["episode"]], sorted(want))]
        frames.append(im[rng.permutation(len(im))[:per]])
    frames = torch.from_numpy(np.concatenate(frames))
    n_val = min(cfg.val_frames, len(frames) // 10 + 1)
    val, train = frames[:n_val], frames[n_val:] if len(frames) > n_val else frames
    vae = VAE(cfg.vae).to(dev)
    opt = torch.optim.AdamW(vae.parameters(), lr=cfg.lr, weight_decay=0.0)
    to = lambda x: x.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
    log = os.path.splitext(cfg.out)[0] + "_log.jsonl"
    os.makedirs(os.path.dirname(os.path.abspath(cfg.out)), exist_ok=True)
    t0 = time.time()
    for step in range(1, cfg.steps + 1):
        lr = cfg.lr * min(1.0, step / 500) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / cfg.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        x = to(train[torch.randint(len(train), (cfg.batch,))])
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            rec, mu, logvar = vae(x)
        loss = F.mse_loss(rec.float(), x) + cfg.beta * VAE.kl(mu.float(), logvar.float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
        opt.step()
        if step % cfg.log_every == 0 or step == cfg.steps:
            vae.eval()
            with torch.no_grad():
                mse = np.mean([F.mse_loss(vae.decode(vae.encode(to(val[i:i + 64]))[0]).clamp(0, 1), to(val[i:i + 64])).item()
                               for i in range(0, len(val), 64)])
            vae.train()
            _log(log, {"step": step, "loss": loss.item(), "val_mse": float(mse), "val_psnr": float(-10 * np.log10(mse)),
                       "lr": lr, "sec": round(time.time() - t0, 1)})
    torch.save({"config": dataclasses.asdict(cfg.vae), "state": vae.state_dict()}, cfg.out)
    return cfg.out


def load_vae(path_or_ckpt, device="cpu") -> tuple[VAE, str]:
    """(VAE, tag); tag names its latent caches (a hash of its weights)."""
    ck = torch.load(path_or_ckpt, map_location="cpu", weights_only=False) if isinstance(path_or_ckpt, str) else path_or_ckpt
    if "vae_state" in ck:                          # a WAM checkpoint carries its VAE
        ck = {"config": ck["vae_cfg"], "state": ck["vae_state"]}
    vae = VAE(VAEConfig(**ck["config"]))
    vae.load_state_dict(ck["state"])
    h = hashlib.sha1()
    for v in ck["state"].values():
        h.update(v.cpu().numpy().tobytes()[:4096])
    return vae.to(device).eval().requires_grad_(False), h.hexdigest()[:10]


@torch.no_grad()
def encode_frames(vae: VAE, images: np.ndarray, device, batch: int = 256) -> np.ndarray:
    """uint8 [N, H, W, 3] -> mean latents float16 [N, C, h, w]."""
    out = []
    for i in range(0, len(images), batch):
        x = torch.from_numpy(np.ascontiguousarray(images[i:i + batch])).to(device).permute(0, 3, 1, 2).float() / 255
        out.append(vae.encode(x)[0].half().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0,), np.float16)


def prepare_latents(paths, vae: VAE, tag: str, device) -> None:
    """Encode every shard whose latent cache (``<shard>.latents-<tag>.npy``) is missing."""
    for p in paths:
        lp = latent_path(p, tag)
        if os.path.exists(lp):
            continue
        with np.load(p, allow_pickle=False) as d:
            z = encode_frames(vae, d["image"], device)
        np.save(lp + ".tmp.npy", z)
        os.replace(lp + ".tmp.npy", lp)


# ----------------------------------------------------------------------------- WAM

@dataclass
class WAMTrainConfig:
    data: list = field(default_factory=list)      # episode shards
    vae: str = ""                                 # VAE checkpoint (ignored with init: the checkpoint has its VAE)
    out: str = "runs/wam/model"
    tasks: list | None = None                     # train on these task classes only (None: every class in the data)
    model: WAMConfig = field(default_factory=WAMConfig)
    steps: int = 50000
    batch: int = 128
    lr: float = 2e-4
    warmup: int = 1000
    weight_decay: float = 0.01
    ema: float = 0.999
    p_world: float = 0.5                          # world samples (move given clean); the rest are policy samples
    p_policy: float = 0.5                         # (1 - p_world - p_policy - p_goal: joint samples)
    p_goal: float = 0.0                           # goal samples (model.target_dim > 0): the executed move, given a
                                                  # hindsight target = where the hand got 1..goal_horizon moves later
    goal_horizon: int = 3
    goal_text_dropout: float = 0.5                # goal samples: instruction zeroed with this prob. (motor prior)
    value_gamma: float = 0.9                      # model.value_head: target = gamma ** (moves from the next observation
                                                  # to the episode's first success); 0 in episodes that never succeed
    hist_noise: float = 0.3                       # history latents get noise of std U(0, hist_noise), told to the model
    hist_dropout: float = 0.1                     # older history frames (not the current one) zeroed with this prob.
    text_dropout: float = 0.1                     # instruction zeroed with this prob. (an unconditional model too)
    policy_labels: str = "dart"                   # dart: expert moves of episodes without random moves | all
    success_weight: float = 1.0
    goal: bool = False                            # add the goal offset (cm) to the state vector (input + predicted)
    max_delta: float = 10.0                       # moves are clipped to this length, as the env does
    val_frac: float = 0.03                        # held-out episodes for the validation metrics
    eval_every: int = 2500
    sample_steps: int = 20
    text_model: str | None = DEFAULT_TEXT_MODEL   # None: hashed stand-in embeddings (tests)
    init: str | None = None                       # fine-tune this WAM checkpoint (keeps its normalization and VAE)
    seed: int = 0
    device: str | None = None


def state_vector(state, object_offset, goal_offset=None, goal: bool = False) -> np.ndarray:
    """The WAM's low-dim state: hand xyz (cm), gripper opening, object offset (cm) [, goal offset (cm)]."""
    parts = [np.asarray(state, np.float32)[..., :4], np.asarray(object_offset, np.float32)[..., :3]]
    if goal:
        g = np.asarray(goal_offset if goal_offset is not None else np.zeros(3), np.float32)[..., :3]
        parts.append(np.where(np.isfinite(g), g, 0.0))
    return np.nan_to_num(np.concatenate(parts, -1)).astype(np.float32)


class Transitions:
    """GPU-resident training tensors: every observation with a next one in its episode is a transition."""

    def __init__(self, data: EpisodeData, mcfg: WAMConfig, cfg: WAMTrainConfig, stats: dict, text_table: dict, device):
        s = data.steps
        ep = s["episode"]
        nxt_same = np.r_[ep[1:] == ep[:-1], False]
        self.rows = np.nonzero(nxt_same)[0]
        first = data.ep_first[ep]                                       # first row of each row's episode
        K, P = mcfg.history, mcfg.n_past
        hist = np.stack([np.maximum(self.rows - (K - 1 - k), first[self.rows]) for k in range(K)], 1)
        acts = clip_move(np.nan_to_num(s["action"], nan=0.0), cfg.max_delta)
        past = []
        for j in range(P, 0, -1):
            r = self.rows - j
            ok = r >= first[self.rows]
            past.append(np.where(ok[:, None], acts[np.maximum(r, 0)], PAD_ACTION))
        label = s["expert_action"][self.rows]
        label_ok = np.isfinite(label).all(1)
        if cfg.policy_labels == "dart":
            label_ok &= data.eps["random_p"][ep[self.rows]] == 0
        label = clip_move(np.nan_to_num(label), cfg.max_delta)
        st = state_vector(s["state"], s["object_offset"], s["goal_offset"], cfg.goal)
        instr = [data.instruction(e) for e in range(data.n_episodes)]
        text = np.stack([text_table[instr[e]] for e in ep[self.rows]])
        T = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt, device=device)
        lm, ls = stats["latent_mean"], stats["latent_std"]
        self.z = torch.empty(s["latent"].shape, dtype=torch.float16, device=device)  # [N, C, H, W], all rows
        for i in range(0, len(self.z), 20000):
            self.z[i:i + 20000] = ((T(s["latent"][i:i + 20000]) - lm) / ls).half()
        self.hist, self.next = T(hist, torch.long), T(self.rows + 1, torch.long)
        self.state = (T(st) - T(stats["state_mean"])) / T(stats["state_std"])           # all rows
        na = lambda a: (T(a) - T(stats["action_mean"])) / T(stats["action_std"])
        self.past = na(np.stack(past, 1))                                                # [M, P, 4]
        self.act, self.label, self.label_ok = na(acts[self.rows]), na(label), T(label_ok)
        self.success = T(s["success"][self.rows + 1])
        if mcfg.value_head:                    # discounted moves to the first success, from each transition's next row
            first_succ = np.full(data.n_episodes, -1)
            for r in np.nonzero(s["success"])[0][::-1]:
                first_succ[ep[r]] = r
            nxt, fs = self.rows + 1, first_succ[ep[self.rows]]
            self.value = T(np.where(fs < 0, 0.0, np.where(nxt <= fs, cfg.value_gamma ** np.maximum(fs - nxt, 0), 1.0)))
        self.text = T(text)
        self.cur = T(self.rows, torch.long)
        if mcfg.target_dim:                     # hindsight targets, one per horizon k = 1 .. goal_horizon
            last = first + data.ep_len[ep] - 1
            R = np.asarray(data.frame, np.float64)
            grip_cmd = np.sign(np.nan_to_num(s["action"][:, 3]))
            tg = []
            for k in range(1, cfg.goal_horizon + 1):
                r = np.minimum(self.rows + k, last[self.rows])
                off = (s["state"][r, :3] - s["state"][self.rows, :3]) @ R           # world -> action frame (R columns)
                g = np.array([next((grip_cmd[j] for j in range(r0 + kk - 1, r0 - 1, -1) if grip_cmd[j] != 0), 0.0)
                              for r0, kk in zip(self.rows, r - self.rows)])
                tg.append(goal_target(off, g))
            self.goal = T(np.stack(tg, 1))                                                # [M, H, target_dim]

    def __len__(self):
        return len(self.rows)

    def batch(self, idx, generator=None):
        h = self.hist[idx]
        b = {"history": self.z[h].float(), "z": self.z[self.next[idx]].float(), "state": self.state[self.cur[idx]],
             "next_state": self.state[self.next[idx]], "past": self.past[idx], "act": self.act[idx],
             "label": self.label[idx], "label_ok": self.label_ok[idx], "success": self.success[idx],
             "text": self.text[idx]}
        if hasattr(self, "goal"):
            k = torch.randint(self.goal.shape[1], (len(idx),), device=self.goal.device, generator=generator)
            b["target"] = self.goal[idx, k]
        if hasattr(self, "value"):
            b["value"] = self.value[idx]
        return b


GOAL_SCALE = 10.0      # cm: target offsets are divided by this


def goal_target(offset_cm, grip) -> np.ndarray:
    """The target input: offset xyz (cm, the action frame) / GOAL_SCALE, the grip command toward it (+1 open, -1
    close, 0 none), and a 'present' flag (all zeros = no target)."""
    offset_cm = np.asarray(offset_cm, np.float32).reshape(-1, 3)
    grip = np.asarray(grip, np.float32).reshape(-1, 1)
    return np.concatenate([offset_cm / GOAL_SCALE, grip, np.ones_like(grip)], 1).astype(np.float32)


def compute_stats(data: EpisodeData, cfg: WAMTrainConfig) -> dict:
    s = data.steps
    z = s["latent"][::max(1, len(s["latent"]) // 20000)].astype(np.float32)      # a subsample is plenty
    zm = float(np.mean(z, dtype=np.float64))
    zs = float(np.sqrt(np.mean((z.astype(np.float32) - zm) ** 2, dtype=np.float64)))
    st = state_vector(s["state"], s["object_offset"], s["goal_offset"], cfg.goal)
    a = np.concatenate([clip_move(s["action"][np.isfinite(s["action"]).all(1)], cfg.max_delta),
                        clip_move(s["expert_action"][np.isfinite(s["expert_action"]).all(1)], cfg.max_delta)])
    return {"latent_mean": zm, "latent_std": max(zs, 1e-6),
            "state_mean": st.mean(0), "state_std": np.maximum(st.std(0), 0.1),
            "action_mean": a.mean(0), "action_std": np.maximum(a.std(0), 0.1)}


def wam_loss(model: WAMDiT, b: dict, ab: torch.Tensor, cfg: WAMTrainConfig, generator=None, train: bool = True):
    """Cosmo's objective with world / policy samples (see the module docstring). Returns (total, parts)."""
    B, dev = len(b["z"]), b["z"].device
    T = len(ab)
    rand = lambda *s: torch.rand(s, device=dev, generator=generator)
    t_obs = torch.randint(T, (B,), device=dev, generator=generator)
    t_act = torch.randint(T, (B,), device=dev, generator=generator)
    u = rand(B)
    world = u < cfg.p_world
    policy = (u >= cfg.p_world) & (u < cfg.p_world + cfg.p_policy)
    goal = ((u >= cfg.p_world + cfg.p_policy) & (u < cfg.p_world + cfg.p_policy + cfg.p_goal)
            if "target" in b else torch.zeros(B, dtype=torch.bool, device=dev))
    t_act = torch.where(world, 0, t_act)
    t_obs = torch.where(policy | goal, T - 1, t_obs)
    a0 = torch.where(policy[:, None], b["label"], b["act"])     # goal samples: the executed move (hindsight)
    a_mask = torch.where(policy, b["label_ok"], (~world).float())
    target = b["target"] * goal[:, None].float() if "target" in b else None
    nz = lambda x: torch.randn(x.shape, device=dev, generator=generator)
    z_t, vz = add_noise(b["z"], t_obs, ab, nz(b["z"]))
    s_t, vs = add_noise(b["next_state"], t_obs, ab, nz(b["next_state"]))
    a_t, va = add_noise(a0, t_act, ab, nz(a0))
    hist, level, text = b["history"], torch.zeros(B, device=dev), b["text"]
    if train:
        if hist.shape[1] > 1 and cfg.hist_dropout > 0:
            drop = rand(B, hist.shape[1], 1, 1, 1) < cfg.hist_dropout
            drop[:, -1] = False                                     # the current frame is the observation: kept
            hist = hist.masked_fill(drop, 0.0)
        level = rand(B) * cfg.hist_noise
        hist = hist + level.view(-1, 1, 1, 1, 1) * nz(hist)
        p_drop = torch.where(goal, cfg.goal_text_dropout, cfg.text_dropout)
        text = text * (rand(B) >= p_drop).float()[:, None]
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        pz, pa, ps, logit = model(z_t, a_t, s_t, t_obs, t_act, text, hist, b["past"], b["state"], level, target=target)
    lf = ((pz.float() - vz) ** 2).mean()
    ls = ((ps.float() - vs) ** 2).mean()
    la = (((pa.float() - va) ** 2).mean(1) * a_mask).sum() / a_mask.sum().clamp_min(1.0)
    wf = world.float()
    logit = logit.float()
    vlogit = None
    if logit.dim() == 2:                       # value_head: [success, value] logits
        logit, vlogit = logit[:, 0], logit[:, 1]
    lsucc = (F.binary_cross_entropy_with_logits(logit, b["success"], reduction="none") * wf).sum() / wf.sum().clamp_min(1.0)
    total = lf + ls + la + cfg.success_weight * lsucc
    parts = {"frame": lf.item(), "state": ls.item(), "action": la.item(), "success": lsucc.item()}
    if vlogit is not None and "value" in b:
        lv = (F.binary_cross_entropy_with_logits(vlogit, b["value"], reduction="none") * wf).sum() / wf.sum().clamp_min(1.0)
        total = total + lv
        parts["value"] = lv.item()
    return total, parts


def _split_episodes(data: EpisodeData, frac: float, seed: int):
    n = data.n_episodes
    perm = np.random.default_rng(seed).permutation(n)
    n_val = int(round(n * frac)) if frac > 0 else 0
    val_ep = np.zeros(n, bool)
    val_ep[perm[:n_val]] = True
    return val_ep


@torch.no_grad()
def validate(model: WAMDiT, tr: Transitions, idx: torch.Tensor, ab, cfg: WAMTrainConfig, stats: dict) -> dict:
    """Sampled metrics on fixed validation transitions, in raw units: the policy's move error (cm, vs the expert),
    grip agreement, the world model's next-latent / state error and the success head's accuracy."""
    model.eval()
    b = tr.batch(idx)
    g = torch.Generator(device=b["z"].device).manual_seed(0)
    a_std = torch.as_tensor(stats["action_std"], device=b["z"].device)
    s_std = torch.as_tensor(stats["state_std"], device=b["z"].device)
    _, _, _, a = sample(model, ab, cfg.sample_steps, "policy", b["text"], b["history"], b["past"], b["state"], generator=g)
    ok = b["label_ok"] > 0
    err = ((a - b["label"]) * a_std)[ok]
    z, s, logit, _ = sample(model, ab, cfg.sample_steps, "world", b["text"], b["history"], b["past"], b["state"],
                            action=b["act"], generator=g)
    if logit.dim() == 2:                       # value_head: [success, value] logits
        vpred = torch.sigmoid(logit[:, 1].float())
        logit = logit[:, 0]
    else:
        vpred = None
    succ = b["success"] > 0.5
    pred = logit > 0
    out = {"val/policy_move_err_cm": err[:, :3].norm(dim=1).mean().item() if ok.any() else float("nan"),
           "val/policy_grip_acc": ((a[:, 3] * a_std[3] + stats["action_mean"][3] > 0)
                                   == (b["label"][:, 3] * a_std[3] + stats["action_mean"][3] > 0))[ok].float().mean().item(),
           "val/world_latent_mse": F.mse_loss(z, b["z"]).item(),
           "val/copy_latent_mse": F.mse_loss(b["history"][:, -1], b["z"]).item(),
           "val/world_hand_err_cm": ((s - b["next_state"]) * s_std)[:, :3].norm(dim=1).mean().item(),
           "val/world_obj_err_cm": ((s - b["next_state"]) * s_std)[:, 4:7].norm(dim=1).mean().item(),
           "val/success_acc": (pred == succ).float().mean().item(),
           "val/success_recall": (pred & succ).float().sum().item() / max(1, succ.sum().item()),
           "val/success_precision": (pred & succ).float().sum().item() / max(1, pred.sum().item())}
    if vpred is not None and "value" in b:
        out["val/value_mae"] = (vpred - b["value"]).abs().mean().item()
    model.train()
    return out


def _to_np(stats):
    return {k: (np.asarray(v, np.float32) if np.ndim(v) else float(v)) for k, v in stats.items()}


def train_wam(cfg: WAMTrainConfig) -> str:
    dev = _device(cfg.device)
    torch.manual_seed(cfg.seed)
    os.makedirs(cfg.out, exist_ok=True)
    log = os.path.join(cfg.out, "log.jsonl")
    init = torch.load(cfg.init, map_location="cpu", weights_only=False) if cfg.init else None
    vae, tag = load_vae(init if init else cfg.vae, dev)
    prepare_latents(cfg.data, vae, tag, dev)
    data = EpisodeData.load(cfg.data, images=False, latents=tag)
    tasks = cfg.tasks or (init["tasks"] if init else None)
    data = data.select(tasks)
    assert data.n_episodes > 0, "no episodes of the requested tasks"
    mcfg = WAMConfig(**init["model_cfg"]) if init else dataclasses.replace(
        cfg.model, latent_channels=vae.cfg.latent_channels, latent_size=vae.cfg.image_size // 2 ** vae.cfg.depth,
        state_dim=10 if cfg.goal else 7)
    if init:
        cfg = dataclasses.replace(cfg, goal=init["train_cfg"].get("goal", False))
    stats = _to_np(init["stats"]) if init else compute_stats(data, cfg)
    text_table = dict(init["text_table"]) if init else instruction_table(cfg.text_model, "cpu")
    new = sorted({data.instruction(e) for e in range(data.n_episodes)} - set(text_table))
    if new:                                  # instructions beyond Metaworld's (e.g. LIBERO's)
        text_table.update(zip(new, embed_texts(new, init["train_cfg"]["text_model"] if init else cfg.text_model)))
    mcfg = dataclasses.replace(mcfg, text_dim=len(next(iter(text_table.values()))))
    val_ep = _split_episodes(data, cfg.val_frac, cfg.seed)
    tr = Transitions(data, mcfg, cfg, stats, text_table, dev)
    is_val = torch.as_tensor(val_ep[data.steps["episode"][tr.rows]], device=dev)
    train_idx = torch.nonzero(~is_val).squeeze(1)
    val_idx = torch.nonzero(is_val).squeeze(1)
    if len(val_idx) == 0:
        val_idx = train_idx[:256]
    val_idx = val_idx[torch.randperm(len(val_idx), generator=torch.Generator().manual_seed(0))[:512].to(dev)]

    model = WAMDiT(mcfg).to(dev)
    if init:
        model.load_state_dict(init["raw"] or init["model"])
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    if init:
        ema.load_state_dict(init["model"])
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim < 2 else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=cfg.lr, betas=(0.9, 0.99))
    ab = alpha_bars(mcfg, dev)
    n_params = sum(p.numel() for p in model.parameters())
    _log(log, {"event": "start", "params_M": round(n_params / 1e6, 2), "transitions": len(tr), "train": len(train_idx),
               "val": len(val_idx), "episodes": data.n_episodes, "tasks": sorted(set(data.eps["env_name"])),
               "label_ok_frac": tr.label_ok.mean().item(), "init": cfg.init})
    meta = {"model_cfg": dataclasses.asdict(mcfg), "vae_cfg": dataclasses.asdict(vae.cfg), "vae_state": vae.state_dict(),
            "stats": stats, "text_table": text_table, "frame": data.frame, "tasks": sorted(set(data.eps["env_name"])),
            "train_cfg": {k: v for k, v in dataclasses.asdict(cfg).items() if k != "model"}, "vae_tag": tag}

    def save(step, name="wam.pt"):
        torch.save({**meta, "step": step, "model": ema.state_dict(), "raw": model.state_dict()}, os.path.join(cfg.out, name))

    t0, run = time.time(), {}
    for step in range(1, cfg.steps + 1):
        lr = cfg.lr * min(1.0, step / max(1, cfg.warmup)) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / cfg.steps)))
        for gr in opt.param_groups:
            gr["lr"] = lr
        idx = train_idx[torch.randint(len(train_idx), (cfg.batch,), device=dev)]
        loss, parts = wam_loss(model, tr.batch(idx), ab, cfg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        d = min(cfg.ema, (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - d)
        for k, v in parts.items():
            run[k] = run.get(k, 0.0) + v
        run["n"] = run.get("n", 0) + 1
        if step % cfg.eval_every == 0 or step == cfg.steps:
            rec = {"step": step, "lr": lr, "grad_norm": gn.item(), "sec": round(time.time() - t0, 1),
                   **{f"train/{k}": v / run["n"] for k, v in run.items() if k != "n"}}
            rec.update(validate(ema, tr, val_idx, ab, cfg, stats))
            _log(log, rec)
            run = {}
            save(step)
    save(cfg.steps)
    return os.path.join(cfg.out, "wam.pt")


def finetune(checkpoint: str, data: list, out: str, steps: int = 5000, lr: float = 5e-5, **kw) -> str:
    """Continue training a WAM checkpoint on (new) episode shards, e.g. real transitions collected while doing RL
    (``data.episode_from_trajectory`` + ``data.save_episodes``). Keeps the checkpoint's VAE, normalization,
    instruction table and task list; ``kw`` overrides other ``WAMTrainConfig`` fields."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    base = {k: v for k, v in ck["train_cfg"].items() if k in {f.name for f in dataclasses.fields(WAMTrainConfig)}}
    base.update(data=list(data), out=out, steps=steps, lr=lr, init=checkpoint, warmup=min(200, steps))
    base.update(kw)
    return train_wam(WAMTrainConfig(**base))
