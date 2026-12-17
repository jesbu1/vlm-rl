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


def shard_frames(d, rows=None, cameras=None) -> np.ndarray:
    """uint8 frames [N, H, W, 3] of a shard's rows: ``image`` (turn-level shards) or, for native shards
    (``vlmrl.wam.native``), the JPEG-coded ``cameras`` (default all) stacked camera after camera."""
    if "image" in d:
        im = d["image"]
        return im if rows is None else im[rows]
    from vlmrl.wam.native import CAMERAS, decode_frames
    return np.concatenate([decode_frames(d[c] if rows is None else d[c][rows]) for c in (cameras or CAMERAS)])


def train_vae(cfg: VAETrainConfig) -> str:
    dev = _device(cfg.device)
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    want = {t if t.endswith("-v3") or ":" in t else f"{t}-v3" for t in cfg.tasks} if cfg.tasks else None
    paths = []
    for p in cfg.data:                                  # shards with frames of the wanted tasks
        with np.load(p, allow_pickle=False) as d:
            if want is None or set(d["ep_env_name"]) & want:
                paths.append(p)
    assert paths, "no frames of the requested tasks"
    frames, per = [], max(1, cfg.max_frames // len(paths))
    for p in paths:
        with np.load(p, allow_pickle=False) as d:
            ok = np.ones(len(d["episode"]), bool) if want is None else np.isin(d["ep_env_name"][d["episode"]], sorted(want))
            rows = np.nonzero(ok)[0]
            native = "image" not in d
            rows = rows[rng.permutation(len(rows))[:per // 2 if native else per]]
            im = shard_frames(d, np.sort(rows))
        frames.append(im)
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


def side_path(shard: str, kind: str, tag: str) -> str:
    """A per-row array cached next to a shard: ``<shard>.<kind>-<tag>.npy``."""
    return f"{shard[:-4] if shard.endswith('.npz') else shard}.{kind}-{tag}.npy"


def prepare_latents(paths, vae: VAE, tag: str, device, cameras=None) -> None:
    """Encode every shard whose latent cache (``<shard>.latents-<tag>.npy``; per camera ``<tag>-<cam>``, native
    shards) is missing."""
    for p in paths:
        for cam in cameras or [None]:
            lp = latent_path(p, tag if cam is None else f"{tag}-{cam}")
            if os.path.exists(lp):
                continue
            with np.load(p, allow_pickle=False) as d:
                z = encode_frames(vae, shard_frames(d, cameras=None if cam is None else [cam]), device)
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
    # native chunks (LIBERO, ``vlmrl/wam/native.py``): every non-world sample is a policy sample on the trace's
    # executed chunk (policy-label traces only), steered by a hindsight target 1..goal_horizon chunks ahead
    native: bool = False
    chunk: int = 16                               # native actions per chunk (a multiple of native.BLOCK)
    cameras: list = field(default_factory=lambda: ["agentview", "wrist"])
    p_target3d: float = 0.4                       # policy samples steered by the 3-D hand target ...
    p_target2d: float = 0.4                       # ... or by its agentview point; the rest are unsteered
    cam_dropout: float = 0.0                      # cameras after the first zeroed in the input with this prob.
    steer_label_kinds: list = field(default_factory=lambda: ["straight", "play"])   # traces whose chunks label
                                                  # steered policy samples only: hindsight-consistent (they went where
                                                  # the target says) but not the task's behaviour (never unsteered)
    unsteered_kinds: list | None = None           # only these traces' chunks label unsteered samples (None: every
                                                  # policy-label trace); the other policy-label traces label steered
                                                  # samples only (e.g. Flex-π's exploratory episodes and branches)
    latents_on_cpu: bool = False                  # keep the frame latents in host memory (a GPU shared with others)
    adv_tag: str = ""                             # advantage quantiles (scripts/wam_advantage.py's tag): every chunk
                                                  # a policy label, the policy conditioned on its quantile q
    adv_dropout: float = 0.15                     # q dropped (present = 0) with this prob.: CFG on q at inference
    world_t_power: float = 0.0                    # > 0: world samples' observation noise skewed high,
                                                  # t = (T - 1) * (1 - u ** p) (the model must use the chunk)
    moved_weight: float = 1.0                     # world samples whose chunk moves the goal object (> 1 cm) weighted so
    moved_obj_weight: float = 1.0                 # ... and, in them, the object's state dims weighted so
    p_rollout: float = 0.0                        # self-forcing (native): this fraction of the batch are world samples
                                                  # whose context (history frames, state, previous chunk) is the model's
                                                  # own world rollout of the 1 .. rollout_chunks - 1 real chunks before
                                                  # them, the loss on the real outcome from there
    rollout_chunks: int = 5                       # the longest rollout trained (chunks, the trained one included)
    rollout_steps: int = 10                       # DDIM steps of the rollout's world samples (as at inference)
    split_batch: bool = False                     # native: a fixed share of world samples (p_world of the batch) drawn
                                                  # from every trace, the policy samples only from traces not in
                                                  # world_only_kinds: world-only data grows without diluting the policy
    world_only_kinds: list = field(default_factory=lambda: ["wam_move", "flexpi_trust_branch"])
    p_rollout_policy: float = 0.0                 # split_batch: this fraction of the policy samples (at random) get
                                                  # the model's own rollout context too and stay policy samples (the
                                                  # executed chunk from imagined frames / state: the executor in
                                                  # imagination then draws the chunks the real one would)
    distill_rows: int = 0                         # split_batch: this many more policy samples per batch, steered by the
                                                  # recorded commands of traces with a ``<shard>.extras`` (Flex-π's
                                                  # steered execution distilled into the 3-D steering slot; only
                                                  # chunks inside one command)
    val_frac: float = 0.03                        # held-out episodes for the validation metrics
    val_rows: int = 512                           # validation transitions sampled at every eval (one batch)
    max_gpu_gb: float | None = None               # hard cap on this process's GPU memory (a GPU shared with others:
                                                  # past it, this run fails with OOM instead of its neighbours)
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


NATIVE_PAD = np.array([0, 0, 0, 0, 0, 0, -1.0], np.float32)      # before the first chunk: still, gripper open
NATIVE_HAND, NATIVE_OBJ = slice(0, 3), slice(8, 11)               # state dims: the hand, the goal object (cm)
VALUE_KINDS = ("demo", "flexpi_clean", "flexpi_dart", "flexpi_explore", "flexpi_policy",   # traces run to the end
               "wam_move")


def native_state(steps: dict) -> np.ndarray:
    """The chunk WAM's low-dim state [N, 14]: hand (cm), axis-angle, fingers (cm), goal object and target (cm)."""
    return np.concatenate([steps["eef"], steps["rot"], steps["fingers"],
                           np.asarray(steps["objects"], np.float32).reshape(-1, 6)], 1).astype(np.float32)


def native_targets(eef_cm, eef_px, grip_libero) -> tuple[np.ndarray, np.ndarray]:
    """Steering inputs toward a segment's end: the 3-D target (offset cm / GOAL_SCALE, grip, present; ``goal_target``)
    and the image-space one (agentview point in [-1, 1], grip, present). ``grip_libero``: the last gripper command of
    the segment (LIBERO: +1 close), as the target's grip (+1 open, -1 close)."""
    g = -np.sign(np.nan_to_num(np.asarray(grip_libero, np.float32))).reshape(-1, 1)
    t3 = goal_target(eef_cm, g)
    t2 = np.concatenate([(np.asarray(eef_px, np.float32).reshape(-1, 2) - 0.5) * 2, g, np.ones_like(g)], 1)
    return t3, t2.astype(np.float32)


class ChunkTransitions:
    """GPU-resident training tensors for the chunk WAM: every row with a whole chunk of finite actions and the row a
    chunk later in the same trace. History: the rows one chunk apart before it; ``past``: the previous chunk."""

    def __init__(self, data: EpisodeData, mcfg: WAMConfig, cfg: WAMTrainConfig, stats: dict, text_table: dict, device):
        from vlmrl.wam.native import BLOCK
        assert cfg.chunk % BLOCK == 0, (cfg.chunk, BLOCK)
        s, R = data.steps, cfg.chunk // BLOCK
        ep = s["episode"]
        N = len(ep)
        first = data.ep_first[ep]
        last = first + data.ep_len[ep] - 1
        acts = np.asarray(s["actions"], np.float32)                           # [N, BLOCK, 7]
        bad = np.r_[0, np.cumsum(~np.isfinite(acts).all((1, 2)))]
        i = np.arange(N)
        ok = (i + R <= last) & (bad[np.minimum(i + R, N)] - bad[i] == 0)
        self.rows = rows = np.nonzero(ok)[0]
        K = mcfg.history
        hist = np.stack([np.maximum(rows - R * (K - 1 - k), first[rows]) for k in range(K)], 1)
        chunk_of = lambda r: np.nan_to_num(acts[r[:, None] + np.arange(R)].reshape(len(r), R * BLOCK, 7))
        act = chunk_of(rows)
        prev = rows - R
        past = np.where((prev >= first[rows])[:, None, None], chunk_of(np.maximum(prev, 0)), NATIVE_PAD)
        T = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt, device=device)
        lm, ls = stats["latent_mean"], stats["latent_std"]
        cams = list(cfg.cameras)[:mcfg.cameras]
        shape = s[f"latent_{cams[0]}"].shape[1:]
        self.z = torch.empty((N, len(cams), *shape) if mcfg.cameras > 1 else (N, *shape), dtype=torch.float16,
                             device="cpu" if cfg.latents_on_cpu else device)
        for j, cam in enumerate(cams):
            for a in range(0, N, 20000):
                v = ((T(s[f"latent_{cam}"][a:a + 20000]) - lm) / ls).half().to(self.z.device)
                if mcfg.cameras > 1:
                    self.z[a:a + 20000, j] = v
                else:
                    self.z[a:a + 20000] = v
        st = (native_state(s) - stats["state_mean"]) / stats["state_std"]
        self.state = T(np.nan_to_num(st))                                      # all rows; unknown -> the mean
        na = lambda a: (T(a) - T(stats["action_mean"])) / T(stats["action_std"])
        self.hist, self.next, self.cur = T(hist, torch.long), T(rows + R, torch.long), T(rows, torch.long)
        pos = np.full(N, -1)
        pos[rows] = np.arange(len(rows))
        self.prev_tr = T(np.where(prev >= first[rows], pos[np.maximum(prev, 0)], -1), torch.long)   # the chunk before
        self.act, self.past = na(act), na(past[:, None])                     # [M, L, 7], [M, 1, L, 7]
        pol = np.asarray(data.eps["policy_ok"], np.float32)[ep[rows]] if "policy_ok" in data.eps else np.ones(len(rows))
        kinds = np.asarray(data.eps["kind"]) if "kind" in data.eps else np.full(data.n_episodes, "demo")
        steer = np.maximum(pol, np.isin(kinds[ep[rows]], list(cfg.steer_label_kinds)).astype(np.float32))
        if cfg.unsteered_kinds is not None:
            pol = pol * np.isin(kinds[ep[rows]], list(cfg.unsteered_kinds))
        self.label_ok, self.steer_ok = T(pol), T(steer)
        self.success = T(s["success"][rows + R])
        if mcfg.value_head:                          # discounted chunks to the first success, from the next row
            first_succ = np.full(data.n_episodes, -1)
            for r in np.nonzero(s["success"])[0][::-1]:
                first_succ[ep[r]] = r
            nxt, fs = rows + R, first_succ[ep[rows]]
            self.value = T(np.where(fs < 0, 0.0, np.where(nxt <= fs, cfg.value_gamma ** (np.maximum(fs - nxt, 0) / R),
                                                              1.0)))
            self.value_ok = T(np.isin(kinds[ep[rows]], VALUE_KINDS))
        instr = [data.instruction(e) for e in range(data.n_episodes)]
        self.text = T(np.stack([text_table[instr[e]] for e in ep[rows]]))
        t3, t2 = [], []
        for k in range(1, cfg.goal_horizon + 1):           # hindsight targets: where the hand got k chunks later
            end = np.minimum(rows + k * R, last[rows])
            a, b = native_targets(s["eef"][end] - s["eef"][rows], s["eef_px"][end], acts[end - 1, BLOCK - 1, 6])
            t3.append(a)
            t2.append(b)
        tg3 = np.stack(t3, 1)
        self.cmd = T(np.zeros(len(rows), bool), torch.bool)
        if "cmd_id" in s:                                 # recorded commands: the 3-D target toward the command's
            cid = s["cmd_id"]                             # end, every horizon (only chunks inside one command)
            inside = (cid[rows] >= 0) & (cid[rows + R - 1] == cid[rows]) & np.isfinite(s["cmd_tgt"][rows]).all(1)
            c3 = goal_target(s["cmd_tgt"][rows] - s["eef"][rows], s["cmd_grip"][rows])
            tg3[inside] = c3[inside][:, None]
            self.cmd = T(inside, torch.bool)
            self.steer_ok = torch.maximum(self.steer_ok, self.cmd.float())
        self.tg3, self.tg2 = T(tg3), T(np.stack(t2, 1))                       # [M, S, 5], [M, S, 4]
        self.p3, self.p2 = cfg.p_target3d, cfg.p_target2d
        ob = np.asarray(s["objects"], np.float32)[:, 0]                       # the goal object's motion per chunk
        self.moved = T(np.nan_to_num(np.linalg.norm(ob[rows + R] - ob[rows], axis=1)))
        if "adv_q" in s:                                  # advantage-conditioned: every chunk a policy label
            q = np.asarray(s["adv_q"], np.float32)[rows]
            self.adv_q = T(np.nan_to_num(q, nan=0.5))
            self.label_ok = self.steer_ok = torch.ones_like(self.label_ok)
        self.adv_dropout = cfg.adv_dropout

    def __len__(self):
        return len(self.rows)

    def context(self, idx):
        """The real context of transitions ``idx``: history frames, state, previous chunk (copies)."""
        z = self.z[self.hist[idx].to(self.z.device)].to(self.tg3.device, non_blocking=True).float()
        return z, self.state[self.cur[idx]], self.past[idx]

    def chain(self, idx, depth: int) -> torch.Tensor:
        """[n, depth + 1] transitions: the ``depth`` chunks before ``idx`` in its trace, then ``idx`` (-1 before the
        trace's start)."""
        out = [idx]
        for _ in range(depth):
            out.append(torch.where(out[-1] >= 0, self.prev_tr[out[-1].clamp_min(0)], -1))
        return torch.stack(out[::-1], 1)

    def batch(self, idx, generator=None):
        dev = self.tg3.device
        zz = lambda rows: self.z[rows.to(self.z.device)].to(dev, non_blocking=True).float()
        b = {"history": zz(self.hist[idx]), "z": zz(self.next[idx]),
             "state": self.state[self.cur[idx]], "next_state": self.state[self.next[idx]], "past": self.past[idx],
             "act": self.act[idx], "label": self.act[idx], "label_ok": self.label_ok[idx], "goal_ok": self.label_ok[idx],
             "success": self.success[idx], "text": self.text[idx]}
        k = torch.randint(self.tg3.shape[1], (len(idx),), device=dev, generator=generator)
        u = torch.rand(len(idx), device=dev, generator=generator)
        c = self.cmd[idx]                                 # command rows: always steered by their command (3-D)
        use3 = ((u < self.p3) | c).float()[:, None]
        use2 = ((u >= self.p3) & (u < self.p3 + self.p2) & ~c).float()[:, None]
        b["target"], b["target2d"] = self.tg3[idx, k] * use3, self.tg2[idx, k] * use2
        b["goal_ok"] = torch.where((use3 + use2)[:, 0] > 0, self.steer_ok[idx], self.label_ok[idx])
        if hasattr(self, "value"):
            b["value"], b["value_ok"] = self.value[idx], self.value_ok[idx]
        b["moved"] = self.moved[idx]
        if hasattr(self, "adv_q"):
            keep = (torch.rand(len(idx), device=dev, generator=generator) >= self.adv_dropout).float()
            b["adv"] = torch.stack([self.adv_q[idx] * keep, keep], 1)
        return b


def command_targets(paths) -> dict:
    """Per row of the shards (in order), the command in progress from ``<shard>.extras`` (``scripts/flexpi_native.py``:
    ``cmd``, ``ep_moves`` (dx, dy, dz) cm in the VLM's move frame + grip (< 0 close), ``ep_move_steps`` cumulative):
    ``cmd_id`` (-1: none / no extras), ``cmd_tgt`` the commanded hand position (world cm: the hand where the command
    started, interpolated between rows, plus the move) and ``cmd_grip`` (+1 open, -1 close, 0 keep)."""
    from vlmrl.flexpi.server import VLM_TO_WORLD
    ids, tgts, grips = [], [], []
    for p in paths:
        with np.load(p, allow_pickle=False) as d:
            ep, t, eef = d["episode"], d["t"].astype(np.float64), d["eef"].astype(np.float64)
        n = len(ep)
        cid, tgt, grip = np.full(n, -1, np.int64), np.full((n, 3), np.nan, np.float32), np.zeros(n, np.float32)
        if os.path.exists(p + ".extras"):
            with open(p + ".extras", "rb") as f, np.load(f, allow_pickle=False) as x:
                cmd, moves, ms = x["cmd"].astype(np.int64), x["ep_moves"], x["ep_move_steps"]
            for e in np.unique(ep):
                r = np.nonzero(ep == e)[0]
                for m in np.unique(cmd[r][cmd[r] >= 0]):
                    if not np.isfinite(moves[e, m]).all():
                        continue
                    t_start = t[r[0]] + (0 if m == 0 else ms[e, m - 1])
                    hand = np.array([np.interp(t_start, t[r], eef[r, j]) for j in range(3)])
                    rm = r[cmd[r] == m]
                    cid[rm], tgt[rm] = m, hand + VLM_TO_WORLD @ moves[e, m, :3]
                    g = moves[e, m, 3]
                    grip[rm] = 0.0 if abs(g) < 1e-6 else (-1.0 if g < 0 else 1.0)
        ids.append(cid)
        tgts.append(tgt)
        grips.append(grip)
    return {"cmd_id": np.concatenate(ids), "cmd_tgt": np.concatenate(tgts), "cmd_grip": np.concatenate(grips)}


def compute_native_stats(data: EpisodeData, cfg: WAMTrainConfig) -> dict:
    s = data.steps
    z = np.concatenate([s[f"latent_{c}"][::max(1, len(s[f"latent_{c}"]) // 20000)].astype(np.float32)
                        for c in cfg.cameras if f"latent_{c}" in s])
    zm = float(np.mean(z, dtype=np.float64))
    zs = float(np.sqrt(np.mean((z - zm) ** 2, dtype=np.float64)))
    st = native_state(s)
    a = np.asarray(s["actions"], np.float32).reshape(-1, 7)
    a = a[np.isfinite(a).all(1)]
    return {"latent_mean": zm, "latent_std": max(zs, 1e-6),
            "state_mean": np.nan_to_num(np.nanmean(st, 0)), "state_std": np.maximum(np.nan_to_num(np.nanstd(st, 0)), 0.1),
            "action_mean": a.mean(0), "action_std": np.maximum(a.std(0), 0.05)}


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


@torch.no_grad()
def world_rollout(model: WAMDiT, tr: ChunkTransitions, chain: torch.Tensor, depth: torch.Tensor, ab, steps: int,
                  text, generator=None):
    """The model's own world rollout of each row's last ``depth`` real chunks of ``chain`` ([n, D + 1],
    ``ChunkTransitions.chain``): from the real context of chain[:, D - depth], world samples given the executed
    chunks, each pushed into the context as inference does (the frames into the history, the predicted state, the
    chunk as the previous one). Returns the context of chain[:, D] (history, state, past) and every step's predicted
    state [n, D, S] (NaN before a row's start)."""
    n, D = chain.shape[0], chain.shape[1] - 1
    hist, state, past = tr.context(chain[torch.arange(n, device=chain.device), D - depth])
    preds = torch.full((n, D, state.shape[1]), float("nan"), device=state.device)
    was = model.training
    model.eval()
    for j in range(D):
        a = torch.nonzero(j >= D - depth).squeeze(1)
        if len(a) == 0:
            continue
        act = tr.act[chain[a, j]]
        z, s, _, _ = sample(model, ab, steps, "world", text[a], hist[a], past[a], state[a], action=act,
                            generator=generator)
        hist[a] = torch.cat([hist[a][:, 1:], z[:, None].to(hist.dtype)], 1)
        state[a], past[a], preds[a, j] = s, act[:, None], s
    model.train(was)
    return hist, state, past, preds


def self_forced(model: WAMDiT, tr: ChunkTransitions, idx, b: dict, ab, cfg: WAMTrainConfig, generator=None) -> dict:
    """Self-forcing: the first ``p_rollout`` of the batch get the model's own rollout context (``world_rollout``,
    1 .. rollout_chunks - 1 chunks, capped at the trace's start); ``b["rolled"]`` marks them (world samples in
    ``wam_loss``, their history not noised: as at inference)."""
    n, D = int(round(len(idx) * cfg.p_rollout)), cfg.rollout_chunks - 1
    b["rolled"] = torch.zeros(len(idx), dtype=torch.bool, device=idx.device)
    b["rolled_policy"] = torch.zeros(len(idx), dtype=torch.bool, device=idx.device)
    if D <= 0:
        return b
    nw = int(b["world"].sum()) if "world" in b else len(idx)
    npol = int(round((len(idx) - nw) * cfg.p_rollout_policy))
    pol = nw + torch.randperm(len(idx) - nw, device=idx.device, generator=generator)[:npol]   # any policy rows
    for rows, key in ((torch.arange(n, device=idx.device), "rolled"), (pol.sort().values, "rolled_policy")):
        if len(rows) == 0:
            continue
        ch = tr.chain(idx[rows], D)
        want = torch.randint(1, D + 1, (len(rows),), device=idx.device, generator=generator)
        depth = torch.minimum(want, (ch >= 0).sum(1) - 1)
        h, s, p, _ = world_rollout(model, tr, ch, depth, ab, cfg.rollout_steps, b["text"][rows], generator)
        sel = torch.nonzero(depth > 0).squeeze(1)
        r = rows[sel]
        b["history"][r], b["state"][r], b["past"][r] = h[sel], s[sel], p[sel]
        b[key][r] = True
    return b


def wam_loss(model: WAMDiT, b: dict, ab: torch.Tensor, cfg: WAMTrainConfig, generator=None, train: bool = True):
    """Cosmo's objective with world / policy samples (see the module docstring). Returns (total, parts)."""
    B, dev = len(b["z"]), b["z"].device
    T = len(ab)
    rand = lambda *s: torch.rand(s, device=dev, generator=generator)
    t_obs = torch.randint(T, (B,), device=dev, generator=generator)
    t_act = torch.randint(T, (B,), device=dev, generator=generator)
    u = rand(B)
    rolled = b.get("rolled", torch.zeros(B, dtype=torch.bool, device=dev))
    f = rolled.float().mean()                   # self-forced rows: world samples; the rest keep p_world overall
    world = rolled | (u < ((cfg.p_world - f) / (1 - f).clamp_min(1e-6)).clamp_min(0.0))
    if "world" in b:                            # split_batch: the batch says which rows are world samples
        world = b["world"] | rolled
    if cfg.native:                              # every other sample: the executed chunk, steered (or not) by the batch
        policy, goal = torch.zeros_like(world), ~world
    else:
        policy = (u >= cfg.p_world) & (u < cfg.p_world + cfg.p_policy)
        goal = ((u >= cfg.p_world + cfg.p_policy) & (u < cfg.p_world + cfg.p_policy + cfg.p_goal)
                if "target" in b else torch.zeros(B, dtype=torch.bool, device=dev))
    t_act = torch.where(world, 0, t_act)
    if cfg.world_t_power > 0:                   # world samples mostly at high observation noise
        hi = ((T - 1) * (1 - rand(B) ** cfg.world_t_power)).round().long()
        t_obs = torch.where(world, hi, t_obs)
    t_obs = torch.where(policy | goal, T - 1, t_obs)
    a0 = torch.where(policy.view(-1, *[1] * (b["act"].dim() - 1)), b["label"], b["act"])   # goal: the executed move
    goal_ok = b.get("goal_ok", torch.ones(B, device=dev))
    a_mask = torch.where(policy, b["label_ok"], torch.where(world, 0.0, goal_ok))
    target = b["target"] * goal[:, None].float() if "target" in b else None
    target2d = b["target2d"] * goal[:, None].float() if "target2d" in b else None
    nz = lambda x: torch.randn(x.shape, device=dev, generator=generator)
    z_t, vz = add_noise(b["z"], t_obs, ab, nz(b["z"]))
    s_t, vs = add_noise(b["next_state"], t_obs, ab, nz(b["next_state"]))
    a_t, va = add_noise(a0, t_act, ab, nz(a0))
    hist, level, text = b["history"], torch.zeros(B, device=dev), b["text"]
    ones = [1] * (hist.dim() - 2)
    if train:
        if hist.shape[1] > 1 and cfg.hist_dropout > 0:
            drop = rand(B, hist.shape[1]).view(B, hist.shape[1], *ones) < cfg.hist_dropout
            drop[:, -1] = False                                     # the current frame is the observation: kept
            hist = hist.masked_fill(drop, 0.0)
        if hist.dim() == 6 and cfg.cam_dropout > 0:                 # [B, K, M, ...]: drop the extra cameras
            keep = torch.ones(B, 1, hist.shape[2], 1, 1, 1, device=dev)
            keep[:, :, 1:] = (rand(B, 1, 1, 1, 1, 1) >= cfg.cam_dropout).float()
            hist = hist * keep
        level = rand(B) * cfg.hist_noise * (~(rolled | b.get("rolled_policy", torch.zeros_like(rolled)))).float()
        hist = hist + level.view(-1, 1, *ones) * nz(hist)
        p_drop = cfg.text_dropout if cfg.native else torch.where(goal, cfg.goal_text_dropout, cfg.text_dropout)
        text = text * (rand(B) >= p_drop).float()[:, None]
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        adv = b["adv"] * (~world)[:, None].float() if "adv" in b else None
        pz, pa, ps, logit = model(z_t, a_t, s_t, t_obs, t_act, text, hist, b["past"], b["state"], level, target=target,
                                  target2d=target2d, adv=adv)
    # contact: world samples whose chunk moves the goal object weigh more, their object dims more again
    moved = (b["moved"] > 1.0).float() * world.float() if "moved" in b else torch.zeros(B, device=dev)
    w = 1.0 + (cfg.moved_weight - 1.0) * moved
    lf = (((pz.float() - vz) ** 2).flatten(1).mean(1) * w).sum() / w.sum()
    dw = torch.ones_like(vs)
    if vs.shape[1] >= 11:                       # native states: the goal object's position dims
        dw[:, NATIVE_OBJ] = 1.0 + (cfg.moved_obj_weight - 1.0) * moved[:, None]
    ls = ((((ps.float() - vs) ** 2) * dw).mean(1) * w).sum() / w.sum()
    la = (((pa.float() - va) ** 2).flatten(1).mean(1) * a_mask).sum() / a_mask.sum().clamp_min(1.0)
    wf = world.float()
    logit = logit.float()
    vlogit = None
    if logit.dim() == 2:                       # value_head: [success, value] logits
        logit, vlogit = logit[:, 0], logit[:, 1]
    lsucc = (F.binary_cross_entropy_with_logits(logit, b["success"], reduction="none") * wf).sum() / wf.sum().clamp_min(1.0)
    total = lf + ls + la + cfg.success_weight * lsucc
    parts = {"frame": lf.item(), "state": ls.item(), "action": la.item(), "success": lsucc.item()}
    if vlogit is not None and "value" in b:
        wv = wf * b["value_ok"] if "value_ok" in b else wf
        lv = (F.binary_cross_entropy_with_logits(vlogit, b["value"], reduction="none") * wv).sum() / wv.sum().clamp_min(1.0)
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
def validate_native(model: WAMDiT, tr: ChunkTransitions, idx: torch.Tensor, ab, cfg: WAMTrainConfig,
                    stats: dict) -> dict:
    """The chunk WAM's sampled metrics on fixed validation rows: the policy's chunk error (mean |action| error per
    step, raw units) and gripper agreement on policy-label rows, by steering input (3-D, 2-D, none); the world model's
    next-latent error against copying the current frames, hand / goal-object error (cm), success and value heads."""
    model.eval()
    g = torch.Generator(device=tr.tg3.device).manual_seed(0)
    b = tr.batch(idx, generator=g)
    dev = b["z"].device
    a_std, a_mean = (torch.as_tensor(stats[k], device=dev) for k in ("action_std", "action_mean"))
    s_std = torch.as_tensor(stats["state_std"], device=dev)
    _, _, _, a = sample(model, ab, cfg.sample_steps, "policy", b["text"], b["history"], b["past"], b["state"],
                        generator=g, target=b["target"], target2d=b["target2d"])
    raw = lambda x: x * a_std + a_mean
    err = (raw(a) - raw(b["label"])).abs()                                   # [B, L, 7]
    grip = ((raw(a)[..., 6] > 0) == (raw(b["label"])[..., 6] > 0)).float().mean(1)
    ok = b["label_ok"] > 0
    out = {}
    for name, m in (("3d", b["target"][:, -1] > 0), ("2d", b["target2d"][:, -1] > 0),
                    ("none", (b["target"][:, -1] == 0) & (b["target2d"][:, -1] == 0))):
        m = m & ok
        out[f"val/policy_{name}_act_err"] = err[m][..., :6].mean().item() if m.any() else float("nan")
        out[f"val/policy_{name}_grip_acc"] = grip[m].mean().item() if m.any() else float("nan")
    z, st, logit, _ = sample(model, ab, cfg.sample_steps, "world", b["text"], b["history"], b["past"], b["state"],
                             action=b["act"], generator=g)
    vpred = None
    if logit.dim() == 2:
        vpred, logit = torch.sigmoid(logit[:, 1].float()), logit[:, 0]
    succ, pred = b["success"] > 0.5, logit > 0
    d = (st - b["next_state"]) * s_std
    out.update({"val/world_latent_mse": F.mse_loss(z, b["z"]).item(),
                "val/copy_latent_mse": F.mse_loss(b["history"][:, -1], b["z"]).item(),
                "val/world_hand_err_cm": d[:, NATIVE_HAND].norm(dim=1).mean().item(),
                "val/copy_hand_err_cm": ((b["state"] - b["next_state"]) * s_std)[:, NATIVE_HAND].norm(dim=1).mean().item(),
                "val/world_obj_err_cm": d[:, NATIVE_OBJ].norm(dim=1).mean().item(),
                "val/success_acc": (pred == succ).float().mean().item(),
                "val/success_recall": (pred & succ).float().sum().item() / max(1, succ.sum().item()),
                "val/success_precision": (pred & succ).float().sum().item() / max(1, pred.sum().item())})
    if vpred is not None and "value" in b:
        m = b["value_ok"] > 0
        out["val/value_mae"] = (vpred - b["value"]).abs()[m].mean().item() if m.any() else float("nan")
    D = max(1, cfg.rollout_chunks - 1)          # open-loop rollouts of the D real chunks before the rows: the state
    ch = tr.chain(idx, D)                       # error after 1 .. D own chunks; the object's where it moved > 1 cm
    full = torch.nonzero((ch >= 0).all(1)).squeeze(1)
    if len(full):
        ch = ch[full]
        _, _, _, preds = world_rollout(model, tr, ch, torch.full((len(full),), D, device=dev), ab, cfg.rollout_steps,
                                       b["text"][full], g)
        truth = torch.stack([tr.state[tr.next[ch[:, j]]] for j in range(D)], 1)
        d, s0 = (preds - truth) * s_std, tr.state[tr.cur[ch[:, 0]]]
        moved = ((truth[:, -1] - s0) * s_std)[:, NATIVE_OBJ].norm(dim=1) > 1.0
        for j in range(D):
            out[f"val/roll{j + 1}_hand_err_cm"] = d[:, j, NATIVE_HAND].norm(dim=1).mean().item()
            out[f"val/roll{j + 1}_obj_err_cm"] = d[:, j, NATIVE_OBJ].norm(dim=1).mean().item()
        nan = float("nan")
        out[f"val/roll{D}_moved_obj_err_cm"] = d[moved, -1][:, NATIVE_OBJ].norm(dim=1).mean().item() if moved.any() else nan
        out[f"val/roll{D}_moved_copy_err_cm"] = (((s0 - truth[:, -1]) * s_std)[moved][:, NATIVE_OBJ].norm(dim=1).mean().item()
                                              if moved.any() else nan)
    model.train()
    return out


@torch.no_grad()
def validate(model: WAMDiT, tr: Transitions, idx: torch.Tensor, ab, cfg: WAMTrainConfig, stats: dict) -> dict:
    """Sampled metrics on fixed validation transitions, in raw units: the policy's move error (cm, vs the expert),
    grip agreement, the world model's next-latent / state error and the success head's accuracy."""
    if cfg.native:
        return validate_native(model, tr, idx, ab, cfg, stats)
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
    if cfg.max_gpu_gb and dev.type == "cuda":
        i = dev.index if dev.index is not None else torch.cuda.current_device()
        total = torch.cuda.get_device_properties(i).total_memory / 1e9
        torch.cuda.set_per_process_memory_fraction(min(1.0, cfg.max_gpu_gb / total), i)
    torch.manual_seed(cfg.seed)
    os.makedirs(cfg.out, exist_ok=True)
    log = os.path.join(cfg.out, "log.jsonl")
    init = torch.load(cfg.init, map_location="cpu", weights_only=False) if cfg.init else None
    vae, tag = load_vae(init if init else cfg.vae, dev)
    cams = list(cfg.cameras) if cfg.native else None
    prepare_latents(cfg.data, vae, tag, dev, cameras=cams)
    data = EpisodeData.load(cfg.data, images=False, latents=tag, cameras=cams)
    if cfg.native and cfg.distill_rows:          # recorded commands of traces with extras (Flex-π's server traces)
        data.steps.update(command_targets(cfg.data))
    if cfg.adv_tag:                              # per-row advantage quantiles (scripts/wam_advantage.py)
        data.steps["adv_q"] = np.concatenate([np.load(side_path(p, "adv", cfg.adv_tag)) for p in cfg.data])
    tasks = cfg.tasks or (init["tasks"] if init else None)
    data = data.select(tasks)
    assert data.n_episodes > 0, "no episodes of the requested tasks"
    native = dict(chunk=cfg.chunk, cameras=len(cams), action_dim=7, state_dim=14, target_dim=5, target2d_dim=4) \
        if cfg.native else dict(state_dim=10 if cfg.goal else 7)
    mcfg = WAMConfig(**init["model_cfg"]) if init else dataclasses.replace(
        cfg.model, latent_channels=vae.cfg.latent_channels, latent_size=vae.cfg.image_size // 2 ** vae.cfg.depth,
        **native)
    if cfg.adv_tag and not mcfg.adv_input:       # a fine-tune adds the advantage input (zero-init: a no-op at first)
        mcfg = dataclasses.replace(mcfg, adv_input=True)
    if init:
        cfg = dataclasses.replace(cfg, goal=init["train_cfg"].get("goal", False))
    stats = _to_np(init["stats"]) if init else (compute_native_stats if cfg.native else compute_stats)(data, cfg)
    text_table = dict(init["text_table"]) if init else instruction_table(cfg.text_model, "cpu")
    new = sorted({data.instruction(e) for e in range(data.n_episodes)} - set(text_table))
    if new:                                  # instructions beyond Metaworld's (e.g. LIBERO's)
        text_table.update(zip(new, embed_texts(new, init["train_cfg"]["text_model"] if init else cfg.text_model)))
    mcfg = dataclasses.replace(mcfg, text_dim=len(next(iter(text_table.values()))))
    val_ep = _split_episodes(data, cfg.val_frac, cfg.seed)
    tr = (ChunkTransitions if cfg.native else Transitions)(data, mcfg, cfg, stats, text_table, dev)
    is_val = torch.as_tensor(val_ep[data.steps["episode"][tr.rows]], device=dev)
    train_idx = torch.nonzero(~is_val).squeeze(1)
    if cfg.native and cfg.split_batch:          # the policy sub-batch: rows of traces that are not world-only
        kinds = np.asarray(data.eps["kind"]) if "kind" in data.eps else np.full(data.n_episodes, "demo")
        pol_rows = ~np.isin(kinds[data.steps["episode"][tr.rows]], list(cfg.world_only_kinds))
        policy_idx = torch.nonzero(~is_val & torch.as_tensor(pol_rows, device=dev)).squeeze(1)
        n_world = int(round(cfg.batch * cfg.p_world))
        distill_idx = torch.nonzero(~is_val & tr.cmd).squeeze(1)
        assert cfg.distill_rows == 0 or len(distill_idx), "distill_rows: no rows with recorded commands"
        assert len(policy_idx) and cfg.p_rollout * (cfg.batch + cfg.distill_rows) <= n_world, \
            "split_batch: policy rows, and self-forcing inside the world share"
    val_idx = torch.nonzero(is_val).squeeze(1)
    if len(val_idx) == 0:
        val_idx = train_idx[:256]
    val_idx = val_idx[torch.randperm(len(val_idx), generator=torch.Generator().manual_seed(0))[:cfg.val_rows].to(dev)]

    model = WAMDiT(mcfg).to(dev)
    strict = not (cfg.adv_tag and not WAMConfig(**init["model_cfg"]).adv_input) if init else True
    if init:
        model.load_state_dict(init["raw"] or init["model"], strict=strict)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    if init:
        ema.load_state_dict(init["model"], strict=strict)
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
    if init:                                     # the starting checkpoint's metrics on the same validation rows
        _log(log, {"step": 0, **validate(ema, tr, val_idx, ab, cfg, stats)})
    for step in range(1, cfg.steps + 1):
        lr = cfg.lr * min(1.0, step / max(1, cfg.warmup)) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / cfg.steps)))
        for gr in opt.param_groups:
            gr["lr"] = lr
        if cfg.native and cfg.split_batch:
            idx = torch.cat([train_idx[torch.randint(len(train_idx), (n_world,), device=dev)],
                             policy_idx[torch.randint(len(policy_idx), (cfg.batch - n_world,), device=dev)],
                             distill_idx[torch.randint(max(1, len(distill_idx)), (cfg.distill_rows,), device=dev)]])
            b = tr.batch(idx)
            b["world"] = torch.arange(len(idx), device=dev) < n_world       # self-forcing takes the first rows
        else:
            idx = train_idx[torch.randint(len(train_idx), (cfg.batch,), device=dev)]
            b = tr.batch(idx)
        if cfg.native and (cfg.p_rollout > 0 or cfg.p_rollout_policy > 0):
            b = self_forced(model, tr, idx, b, ab, cfg)
        loss, parts = wam_loss(model, b, ab, cfg)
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
