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
        layout; ``model._cmd_add``: {B * S: [B * S, hidden]})."""
        add = (getattr(model, "_cmd_add", None) or {}).get(int(out.shape[0]))
        return out if add is None else out + add.to(out.dtype)

    ve.time_embedding.register_forward_hook(add_command)
    impl = model._predict_joint_noise_unified_impl
    ps = ve.patch_size

    def conditioned(*args, cmd=None, **kw):
        if cmd is None:
            model._cmd_add = None
            return impl(*args, **kw)
        lv, ld = kw["latents_video"], kw["latents_dino"]
        B, _, lt, h, w = lv.shape
        e = ve.cmd_embed(cmd.to(device))                                     # [B, F, hidden]
        assert e.shape[1] == lt - 1, (e.shape, lt)
        tpf = (h // int(ps[1])) * (w // int(ps[2]))
        zero = torch.zeros_like(e[:, :1])
        per_frame = torch.cat([zero, e], 1)                                  # frame 0 is the observation
        add = {B * lt * tpf: per_frame.repeat_interleave(tpf, 1).reshape(B * lt * tpf, -1)}
        nd, dtpf = int(ld.shape[2]), int(ld.shape[3])
        if nd > 1:                                                           # DINO's future frames: the window's end
            dframes = torch.cat([zero, e[:, -1:].expand(-1, nd - 1, -1)], 1)
            add[B * nd * dtpf] = dframes.repeat_interleave(dtpf, 1).reshape(B * nd * dtpf, -1)
        model._cmd_add = add
        try:
            return impl(*args, **kw)
        finally:
            model._cmd_add = None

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
    torch.save({"format": "flexpi-cmd-v1", "cmd_embed": {k: v.detach().cpu() for k, v in
                                                         model.video_expert.cmd_embed.state_dict().items()},
                "lora": lora, "lora_config": spec.to_dict() if (spec is not None and lora) else None, **meta}, path)


def load(model, path: str):
    """``save``'s file into a model (adds the command conditioning and the adapters as needed)."""
    payload = torch.load(path, map_location="cpu")
    assert payload.get("format") == "flexpi-cmd-v1", path
    enable_command_conditioning(model)
    model.video_expert.cmd_embed.load_state_dict(payload["cmd_embed"])
    if payload.get("lora"):
        from flexpi.models.lora import LoRASpec, has_lora, inject_lora
        if not has_lora(model.mot):
            inject_lora(model, LoRASpec(**payload["lora_config"]))
        missing, unexpected = model.mot.load_state_dict(payload["lora"], strict=False)
        assert not unexpected, unexpected[:4]
    dev = next(model.video_expert.parameters()).device
    model.to(dev)
    return payload
