"""Command-conditioned imagination: Flex-π's visual future conditioned on the hand's displacement (and grip).

Flex-π's visual streams read nothing but the observation and the instruction, and reading a 32-step action chunk did
not train at the budget tried (``vlmrl.flexpi.runtime.enable_action_conditioning``). The steering command itself is a
far simpler signal: where the hand goes (``disp``, m, world frame) and the gripper. ``enable_command_conditioning``
adds it to the *timestep embedding* of every future-frame token of the video, DINO and pointmap streams (as DiTs
take class labels: the sum then drives every block's AdaLN shift / scale / gate), through a new MLP whose last layer
starts at zero, so the model starts as released. Trained on recorded windows labelled in hindsight with the hand's
realized cumulative displacement at each future latent frame (``window_command``), it imagines the future of a
commanded move; the action expert, which reads the future in the joint regime, then acts on it
(``vlmrl.flexpi.imagine.act``), or a ``trust``-steered chunk is executed and the imagination is its prediction.

Per future latent frame ``f`` (covering steps up to ``F_f``) the features are: the cumulative displacement at ``F_f``
and at the window's end (/ ``SCALE``), the gripper at ``F_f`` (1 closed, 0 open) and ``F_f`` / horizon.
"""
from __future__ import annotations

import contextlib

import numpy as np
import torch

SCALE = 0.1                       # m: displacements are fed in units of 10 cm
DIN = 8


class CommandEmbed(torch.nn.Module):
    def __init__(self, hidden: int, din: int = DIN, width: int = 1024):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(din, width), torch.nn.SiLU(), torch.nn.Linear(width, width),
                                       torch.nn.SiLU(), torch.nn.Linear(width, hidden))
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        return self.net(c.to(self.net[0].weight.dtype))


def frame_steps(fp) -> tuple[list[int], int]:
    """The last action step covered by each future latent frame of the video / pointmap streams, and DINO's one."""
    H = fp.horizon
    lt = (int(fp.cfg.data.train.num_frames) - 1) // int(fp.cfg.data.train.action_video_freq_ratio)
    lt = lt // fp.model.vae.temporal_downsample_factor + 1
    return [round(H * f / (lt - 1)) for f in range(1, lt)], H


def features(cum: np.ndarray, grip: np.ndarray, steps: list[int], horizon: int) -> np.ndarray:
    """[B, F, DIN] command features from cumulative displacements ``cum`` [B, F, 3] (m) at ``steps`` (the last of which
    is the window's end) and the gripper ``grip`` [B, F] (1 closed, 0 open) there."""
    cum = np.asarray(cum, np.float32)
    B, F, _ = cum.shape
    frac = np.broadcast_to(np.asarray(steps, np.float32)[None, :, None] / horizon, (B, F, 1))
    end = np.broadcast_to(cum[:, -1:], cum.shape)
    return np.concatenate([cum / SCALE, end / SCALE, np.asarray(grip, np.float32)[..., None], frac], -1)


def command_features(fp, disp: np.ndarray, n: np.ndarray, grip: np.ndarray) -> np.ndarray:
    """Features of commanded moves: ``disp`` [B, 3] (m) covered at a constant pace over the first ``n`` [B] steps,
    with the gripper ``grip`` [B] (env units: +1 close) throughout."""
    steps, H = frame_steps(fp)
    disp = np.asarray(disp, np.float64).reshape(-1, 3)
    n = np.broadcast_to(np.asarray(n, np.float64).reshape(-1), (len(disp),))
    frac = np.minimum(1.0, np.asarray(steps)[None] / np.maximum(n[:, None], 1.0))       # [B, F]
    g = np.broadcast_to((np.asarray(grip, np.float64).reshape(-1, 1) > 0).astype(np.float64), frac.shape)
    return features(disp[:, None] * frac[..., None], g, steps, H)


def window_command(fp, state: np.ndarray, f0: int = 0, stride: int = 4) -> np.ndarray:
    """Hindsight features [F, DIN] of a recorded window from its per-frame states (every ``stride`` steps; 8-D: eef
    xyz, axis-angle, two finger joints): the hand's realized cumulative displacement and the gripper at each future
    latent frame's last step."""
    steps, H = frame_steps(fp)
    idx = [f0 + s // stride for s in steps]
    cum = np.stack([state[i, :3] - state[f0, :3] for i in idx])[None]
    grip = (np.array([state[i, 6] for i in idx]) < 0.02).astype(np.float32)[None]        # fingers in: closed
    return features(cum, grip, steps, H)[0]


def moves_command(fp, state: np.ndarray, frame_t: np.ndarray, moves_vlm: np.ndarray, move_steps: np.ndarray,
                  stride: int = 4) -> np.ndarray:
    """Features [F, DIN] of a recorded window that starts with a commanded move (``flexpi_collect.py --branch``
    files: ``moves`` [M, 4] in the VLM's frame, cm and grip; ``move_steps``: executed steps after each, cumulative):
    the commanded path, each move covered at a constant pace (``steps_for``) from where the hand was when it began
    (the realized position, interpolated between recorded frames), and the commanded gripper. A single move is
    exactly ``command_features`` of its displacement, as commanded at inference."""
    from vlmrl.flexpi.server import VLM_TO_WORLD
    from vlmrl.flexpi.steer import steps_for
    steps, H = frame_steps(fp)
    pos = lambda t: np.array([np.interp(t, frame_t, state[:, c]) for c in range(3)])
    closed0 = bool(state[0, 6] < 0.02)
    starts = np.r_[0, np.asarray(move_steps[:-1], np.float64)]
    cum, grip = [], []
    for t in steps:
        i = int(np.searchsorted(starts, t, side="right") - 1)                   # the move in progress at step t
        d = VLM_TO_WORLD @ (np.asarray(moves_vlm[i][:3], np.float64) / 100.0)
        n = float(steps_for(np.linalg.norm(d), horizon=H))
        p0 = pos(starts[i]) - state[0, :3]
        cum.append(p0 + d * min(1.0, (t - starts[i]) / n))
        closed = closed0
        for j in range(i + 1):                                                  # the grip as commanded so far
            gj = float(moves_vlm[j][3])                                         # VLM: < 0 close, > 0 open, 0 keep
            closed = closed if abs(gj) < 1e-6 else gj < 0
        grip.append(float(closed))
    return features(np.stack(cum)[None], np.array(grip)[None], steps, H)[0]


# ---------------------------------------------------------------------------- command maps (spatial conditioning)
def load_cameras(path: str) -> dict:
    """``scripts/flexpi_cameras.py``'s JSON: per suite, the agentview camera (``K``, ``cam_to_world``), the wrist
    camera (``K_wrist``, ``eef_to_wrist``) and the render ``size``; numpy arrays."""
    import json
    raw = json.load(open(path))
    return {s: {k: (np.asarray(v, np.float64) if isinstance(v, list) else v) for k, v in c.items()} for s, c in raw.items()}


def axis_angle_to_matrix(r: np.ndarray) -> np.ndarray:
    r = np.asarray(r, np.float64)
    th = np.linalg.norm(r)
    if th < 1e-9:
        return np.eye(3)
    k = r / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def gaussian(size: int, uv: np.ndarray | None, sigma: float) -> np.ndarray:
    """A [size, size] blob at pixel ``uv`` (x right, y down) of an image as stored, 0 if ``uv`` is None."""
    if uv is None or not np.all(np.isfinite(uv)):
        return np.zeros((size, size), np.float32)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    return np.exp(-((x - uv[0]) ** 2 + (y - uv[1]) ** 2) / (2 * sigma ** 2)).astype(np.float32)


def to_stored(uv: np.ndarray, size: int, upright_pinhole: bool = True) -> np.ndarray:
    """A pinhole pixel (x right, y down) -> the same point in a frame as LIBERO datasets store it (the render rotated
    180 degrees: the upright view mirrored left-right). ``upright_pinhole``: the pinhole's y counts from the top of
    the upright view (else from the top of the raw, vertically flipped render)."""
    u, v = float(uv[0]), float(uv[1])
    row = v if upright_pinhole else size - 1 - v
    return np.array([size - 1 - u, row])


def command_images(cams: dict, hand: np.ndarray, rot: np.ndarray, targets: np.ndarray, closed: np.ndarray,
                   sigma: float = 6.0, upright_pinhole: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Per future frame, the command drawn as images aligned with the agentview and wrist frames (as stored):
    red = a blob where the hand should be (``targets`` [F, 3], world m), green = where it is now (agentview only),
    blue = red where the gripper should be closed (``closed`` [F]). The wrist camera is the hand's at the start
    (``hand``, ``rot`` [3, 3]). Returns uint8 [F, size, size, 3] twice."""
    from vlmrl.flexpi.command import project
    S = int(cams["size"])
    T_w = np.eye(4)
    T_w[:3, :3], T_w[:3, 3] = rot, hand
    wrist_pose = T_w @ cams["eef_to_wrist"]
    def px(p, K, T):
        cam = np.linalg.inv(T) @ np.r_[p, 1.0]
        if cam[2] <= 1e-3:
            return None
        uv = project(p[None], K, T)[0]
        return to_stored(uv, S, upright_pinhole) if (-S < uv[0] < 2 * S and -S < uv[1] < 2 * S) else None
    now = gaussian(S, px(hand, cams["K"], cams["cam_to_world"]), sigma)
    agent, wrist = [], []
    for t, c in zip(np.asarray(targets, np.float64), np.asarray(closed, np.float64)):
        ga = gaussian(S, px(t, cams["K"], cams["cam_to_world"]), sigma)
        gw = gaussian(S, px(t, cams["K_wrist"], wrist_pose), sigma * 2)
        agent.append(np.stack([ga, now, ga * c], -1))
        wrist.append(np.stack([gw, np.zeros_like(gw), gw * c], -1))
    u8 = lambda x: (np.clip(np.stack(x), 0, 1) * 255).round().astype(np.uint8)
    return u8(agent), u8(wrist)


@torch.no_grad()
def command_maps(fp, agent: np.ndarray, wrist: np.ndarray, pool: int = 16) -> torch.Tensor:
    """Command images (``command_images``) composited exactly as Flex-π composites its cameras, at the video latents'
    resolution: [F, 3, H / pool, W / pool] in [0, 1]."""
    out = []
    z = np.zeros((agent.shape[1], agent.shape[2]), np.uint16)
    for a, w in zip(agent, wrist):
        img = fp.inputs_from_frames(a, w, np.zeros(8, np.float32), z, z)["image"].float()      # [1, 3, 448, 512]
        out.append(torch.nn.functional.avg_pool2d((img + 1) / 2, pool)[0])
    return torch.stack(out)


def marked(img: np.ndarray, heat: np.ndarray, closed: float) -> np.ndarray:
    """A frame (uint8) with a disc painted where ``heat`` (a command image's red channel, uint8) is: red where the
    hand should end with the gripper open, blue closed."""
    alpha = np.clip(heat.astype(np.float32) / 255.0 * 1.5, 0, 1)[..., None]
    color = np.array([0, 60, 255] if closed > 0.5 else [255, 40, 0], np.float32)
    return (img.astype(np.float32) * (1 - alpha) + color * alpha).round().astype(np.uint8)


@torch.no_grad()
def goal_latent(fp, agent: np.ndarray, wrist: np.ndarray) -> torch.Tensor:
    """A goal image (agentview and wrist frames as stored) as one clean latent frame [48, 1, h, w], encoded as Flex-π
    encodes its first frame."""
    z = np.zeros(agent.shape[:2], np.uint16)
    img = fp.inputs_from_frames(agent, wrist, np.zeros(8, np.float32), z, z)["image"].to(fp.device, torch.bfloat16)
    return fp.model._encode_input_image_latents_tensor(input_image=img, tiled=False)[0]


def make_cmd(fp, feat: np.ndarray, mode: str = "feat", cams: dict | None = None, suites: list[str] | None = None,
             states: np.ndarray | None = None, upright_pinhole: bool = True, frames: list | None = None) -> dict:
    """The ``cmd`` of a batch from its command features ``feat`` [B, F, DIN] (``command_features``,
    ``moves_command``, ``window_command``): ``mode`` "feat" (the timestep-embedding path), "maps" (command maps drawn
    from the same targets: ``cams`` from ``load_cameras``, each row's suite and start state [B, 8]: eef xyz,
    axis-angle, fingers), "both", or "goal" (a goal slot: the start frames, ``frames`` [(agentview, wrist)] as stored,
    with a disc where the hand should end, as an extra clean latent frame the future frames and the actions attend
    to)."""
    feat = np.asarray(feat, np.float32)
    out = {"feat": torch.as_tensor(feat, device=fp.device) if mode in ("feat", "both") else None, "maps": None,
           "goal": None}
    if mode == "goal":
        goals = []
        for f, suite, st, (ag, wr) in zip(feat, suites, np.asarray(states, np.float64), frames):
            c = cams[suite] if suite in cams else cams["_".join(suite.split("_")[:2])]
            a, w = command_images(c, st[:3], axis_angle_to_matrix(st[3:6]), st[:3] + f[-1:, :3] * SCALE, f[-1:, 6],
                                  upright_pinhole=upright_pinhole)
            goals.append(goal_latent(fp, marked(ag, a[0, ..., 0], f[-1, 6]), marked(wr, w[0, ..., 0], f[-1, 6])))
        out["goal"] = torch.stack(goals)
        return out
    if mode in ("maps", "both"):
        maps = []
        for f, suite, st in zip(feat, suites, np.asarray(states, np.float64)):
            c = cams[suite] if suite in cams else cams["_".join(suite.split("_")[:2])]
            targets = st[:3] + f[:, :3] * SCALE
            a, w = command_images(c, st[:3], axis_angle_to_matrix(st[3:6]), targets, f[:, 6],
                                  upright_pinhole=upright_pinhole)
            maps.append(command_maps(fp, a, w))
        out["maps"] = torch.stack(maps).to(fp.device)
    return out


class CommandMapEmbed(torch.nn.Module):
    """Command maps [B, F, C, h, w] (latent resolution) -> per-token addends [B, F, (h / p) (w / p), hidden] for the
    video and pointmap tokens (patch ``p`` as the video's), zero at initialisation."""

    def __init__(self, hidden: int, channels: int = 3, patch: int = 2, width: int = 1024):
        super().__init__()
        self.patch = patch
        self.net = torch.nn.Sequential(torch.nn.Linear(channels * patch * patch, width), torch.nn.SiLU(),
                                       torch.nn.Linear(width, hidden))
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)

    def forward(self, maps: torch.Tensor) -> torch.Tensor:
        B, F, C, h, w = maps.shape
        p = self.patch
        x = maps.reshape(B, F, C, h // p, p, w // p, p).permute(0, 1, 3, 5, 2, 4, 6).reshape(B, F, (h // p) * (w // p), -1)
        return self.net(x.to(self.net[0].weight.dtype))


def _sinusoid(dim: int, pos: torch.Tensor) -> torch.Tensor:
    """Wan's sinusoidal timestep embedding (``flexpi.models.wan_video_dit.sinusoidal_embedding_1d``)."""
    x = torch.outer(pos.double(), torch.pow(10000, -torch.arange(dim // 2, dtype=torch.float64,
                                                                 device=pos.device).div(dim // 2)))
    return torch.cat([torch.cos(x), torch.sin(x)], 1).to(pos.dtype)


def enable_command_conditioning(model, device=None):
    """Add ``video_expert.cmd_embed`` and route its output into the timestep embeddings of future-frame tokens
    whenever ``_predict_joint_noise_unified_impl`` gets ``cmd=`` ([B, F, DIN] features, F = future latent frames)."""
    if getattr(model, "_cmd_patched", False):
        return model
    ve = model.video_expert
    device = device or next(ve.parameters()).device
    ve.cmd_embed = CommandEmbed(int(ve.hidden_dim)).to(device)

    def add_command(module, inputs, out):
        """The command's per-token addend registered for this call's token count (video and pointmap share a
        layout; ``model._cmd_add``: {B * S: [B * S, hidden]}); a goal slot's tokens get the clean (t = 0) embedding
        (``model._goal_rows``: (B * S, frames, tokens per frame, embedding))."""
        add = (getattr(model, "_cmd_add", None) or {}).get(int(out.shape[0]))
        out = out if add is None else out + add.to(out.dtype)
        g = getattr(model, "_goal_rows", None)
        if g is not None and int(out.shape[0]) == g[0]:
            out = out.clone().reshape(-1, g[1], g[2], out.shape[-1])
            out[:, -1] = g[3].to(out.dtype)
            out = out.reshape(g[0], -1)
        return out

    ve.time_embedding.register_forward_hook(add_command)
    ve.cmd_map_embed = CommandMapEmbed(int(ve.hidden_dim), patch=int(ve.patch_size[1])).to(device)
    pre_dit, embed_pt = ve.pre_dit, model._embed_pointmap

    def pre_dit_cmd(*args, **kw):
        out = pre_dit(*args, **kw)
        tok = getattr(model, "_cmd_tok", None)
        if tok is not None and out["tokens"].shape[1] == tok.shape[1]:
            out = {**out, "tokens": out["tokens"] + tok.to(out["tokens"].dtype)}
        return out

    def embed_pt_cmd(*args, **kw):
        tokens, ptpf, meta = embed_pt(*args, **kw)
        tok = getattr(model, "_cmd_tok", None)
        if tok is not None and tokens.shape[1] == tok.shape[1]:
            tokens = tokens + tok.to(tokens.dtype)
        return tokens, ptpf, meta

    ve.pre_dit, model._embed_pointmap = pre_dit_cmd, embed_pt_cmd
    impl = model._predict_joint_noise_unified_impl
    ps = ve.patch_size

    def conditioned(*args, cmd=None, **kw):
        """``cmd``: [B, F, DIN] features (into the timestep embeddings), or {"feat": ..., "maps": [B, F, C, h, w]}
        (command maps at the latents' resolution, ``command_maps``: added to the future frames' video and pointmap
        tokens); either part may be None."""
        if cmd is None:
            model._cmd_add = model._cmd_tok = None
            return impl(*args, **kw)
        feat, maps = (cmd.get("feat"), cmd.get("maps")) if isinstance(cmd, dict) else (cmd, None)
        goal = cmd.get("goal") if isinstance(cmd, dict) else None
        if goal is not None:                     # the goal slot: one more (clean) latent frame after the future ones
            lv0 = kw["latents_video"]
            kw = {**kw, "latents_video": torch.cat([lv0, goal.to(lv0.dtype)], 2)}
            B_, _, lt1, h_, w_ = kw["latents_video"].shape
            tpf_ = (h_ // int(ps[1])) * (w_ // int(ps[2]))
            with torch.no_grad():
                try:
                    from flexpi.models.wan_video_dit import sinusoidal_embedding_1d
                except ImportError:                     # (tests without Flex-π)
                    sinusoidal_embedding_1d = _sinusoid
                model._goal_rows = None
                e0 = ve.time_embedding(sinusoidal_embedding_1d(ve.freq_dim, torch.zeros(1, device=device)).to(
                    next(ve.time_embedding.parameters()).dtype))[0]
            model._goal_rows = (B_ * lt1 * tpf_, lt1, tpf_, e0)
            try:
                out = conditioned(*args, cmd={**cmd, "goal": None}, **kw)
            finally:
                model._goal_rows = None
            pv = out[0][:, :, :lv0.shape[2]]
            return (pv, *out[1:])
        lv, ld = kw["latents_video"], kw["latents_dino"]
        B, _, lt, h, w = lv.shape
        tpf = (h // int(ps[1])) * (w // int(ps[2]))
        add = {}
        if feat is not None:
            e = ve.cmd_embed(feat.to(device))                                # [B, F, hidden]
            assert e.shape[1] == lt - 1, (e.shape, lt)
            zero = torch.zeros_like(e[:, :1])
            per_frame = torch.cat([zero, e], 1)                              # frame 0 is the observation
            add[B * lt * tpf] = per_frame.repeat_interleave(tpf, 1).reshape(B * lt * tpf, -1)
            nd, dtpf = int(ld.shape[2]), int(ld.shape[3])
            if nd > 1:                                                       # DINO's future frames: the window's end
                dframes = torch.cat([zero, e[:, -1:].expand(-1, nd - 1, -1)], 1)
                add[B * nd * dtpf] = dframes.repeat_interleave(dtpf, 1).reshape(B * nd * dtpf, -1)
        tok = None
        if maps is not None:
            m_ = ve.cmd_map_embed(maps.to(device))                           # [B, F, tpf, hidden]
            assert m_.shape[1] == lt - 1 and m_.shape[2] == tpf, (m_.shape, lt, tpf)
            tok = torch.cat([torch.zeros_like(m_[:, :1]), m_], 1).reshape(B, lt * tpf, -1)
        model._cmd_add, model._cmd_tok = add, tok
        try:
            return impl(*args, **kw)
        finally:
            model._cmd_add = model._cmd_tok = None

    model._predict_joint_noise_unified_impl = conditioned
    model._cmd_patched = True
    return model


@contextlib.contextmanager
def lora_off(model):
    """The LoRA adapters switched off for the duration (e.g. Flex-π's action-only policy path, as released)."""
    mods = [m for m in model.modules() if hasattr(m, "lora_scaling")]
    old = [m.lora_scaling for m in mods]
    for m in mods:
        m.lora_scaling = 0.0
    try:
        yield
    finally:
        for m, s in zip(mods, old):
            m.lora_scaling = s


def save(model, path: str, **meta):
    """The command embedding and any LoRA adapters (with their config) in one file."""
    lora = {k: v.detach().cpu() for k, v in model.mot.state_dict().items() if k.endswith(("lora_A", "lora_B"))}
    spec = getattr(model, "lora_spec", None)
    sd = lambda m: {k: v.detach().cpu() for k, v in m.state_dict().items()}
    torch.save({"format": "flexpi-cmd-v1", "cmd_embed": sd(model.video_expert.cmd_embed),
                "cmd_map_embed": sd(model.video_expert.cmd_map_embed),
                "lora": lora, "lora_config": spec.to_dict() if (spec is not None and lora) else None, **meta}, path)


def load(model, path: str):
    """``save``'s file into a model (adds the command conditioning and the adapters as needed)."""
    payload = torch.load(path, map_location="cpu")
    assert payload.get("format") == "flexpi-cmd-v1", path
    enable_command_conditioning(model)
    model.video_expert.cmd_embed.load_state_dict(payload["cmd_embed"])
    if "cmd_map_embed" in payload:
        model.video_expert.cmd_map_embed.load_state_dict(payload["cmd_map_embed"])
    if payload.get("lora"):
        from flexpi.models.lora import LoRASpec, has_lora, inject_lora
        if not has_lora(model.mot):
            inject_lora(model, LoRASpec(**payload["lora_config"]))
        missing, unexpected = model.mot.load_state_dict(payload["lora"], strict=False)
        assert not unexpected, unexpected[:4]
    dev = next(model.video_expert.parameters()).device
    model.to(dev)
    return payload
