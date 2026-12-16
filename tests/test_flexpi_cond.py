"""Command-conditioned imagination (vlmrl/flexpi/cond.py): features and the timestep-embedding hook, on a toy model."""
from types import SimpleNamespace

import numpy as np
import torch

from vlmrl.flexpi import cond


class _Toy(torch.nn.Module):
    """A model whose joint forward returns the timestep embeddings of its video and DINO tokens."""

    def __init__(self):
        super().__init__()
        self.video_expert = torch.nn.Module()
        self.video_expert.hidden_dim, self.video_expert.patch_size = 8, (1, 2, 2)
        self.video_expert.time_embedding = torch.nn.Linear(4, 8)
        self.mot = torch.nn.Linear(1, 1)

    def _predict_joint_noise_unified_impl(self, latents_video, latents_dino, **kw):
        B, _, lt, h, w = latents_video.shape
        te = self.video_expert.time_embedding
        v = te(torch.ones(B * lt * (h // 2) * (w // 2), 4)).reshape(B, lt, -1, 8)
        d = te(torch.ones(B * latents_dino.shape[2] * latents_dino.shape[3], 4)).reshape(B, latents_dino.shape[2], -1, 8)
        return v, d


def _fp():
    return SimpleNamespace(horizon=32, cfg=SimpleNamespace(data=SimpleNamespace(train=SimpleNamespace(
        num_frames=33, action_video_freq_ratio=4))), model=SimpleNamespace(vae=SimpleNamespace(temporal_downsample_factor=4)))


def test_features():
    fp = _fp()
    assert cond.frame_steps(fp) == ([16, 32], 32)
    f = cond.command_features(fp, [[0.1, 0, 0]], [16], [1.0])
    assert f.shape == (1, 2, cond.DIN)
    assert np.allclose(f[0, :, 0], [1.0, 1.0]) and np.allclose(f[0, :, 3], [1.0, 1.0]) and np.allclose(f[0, :, 6], 1)
    f = cond.command_features(fp, [[0.0, 0.2, 0]], [32], [-1.0])
    assert np.allclose(f[0, :, 1], [1.0, 2.0]) and np.allclose(f[0, :, 4], [2.0, 2.0]) and np.allclose(f[0, :, 6], 0)
    st = np.zeros((10, 8))
    st[:, 0] = np.arange(10) * 0.01                       # 1 cm per frame (4 steps)
    st[:, 6] = 0.039
    st[8:, 6] = 0.01                                      # closed by the window's end
    w = cond.window_command(fp, st)
    assert np.allclose(w[:, 0] * cond.SCALE, [0.04, 0.08]) and np.allclose(w[:, 6], [0, 1])
    assert np.allclose(cond.window_command(fp, st, f0=1)[:, 0] * cond.SCALE, [0.04, 0.08])


def test_hook_conditions_future_frames_only():
    m = _Toy()
    base = m._predict_joint_noise_unified_impl
    lv, ld = torch.zeros(2, 3, 3, 4, 4), torch.zeros(2, 5, 2, 6, 1)
    ref_v, ref_d = base(latents_video=lv, latents_dino=ld)
    cond.enable_command_conditioning(m, device="cpu")
    c = torch.as_tensor(cond.command_features(_fp(), [[0.1, 0, 0], [0, 0, 0.05]], [32, 32], [1, -1]))
    v, d = m._predict_joint_noise_unified_impl(latents_video=lv, latents_dino=ld, cmd=c)
    assert torch.allclose(v, ref_v) and torch.allclose(d, ref_d)            # zero-initialised: as released
    torch.nn.init.normal_(m.video_expert.cmd_embed.net[-1].weight)
    v, d = m._predict_joint_noise_unified_impl(latents_video=lv, latents_dino=ld, cmd=c)
    assert torch.allclose(v[:, 0], ref_v[:, 0]) and torch.allclose(d[:, 0], ref_d[:, 0])      # the observation
    assert not torch.allclose(v[:, 1:], ref_v[:, 1:]) and not torch.allclose(d[:, 1], ref_d[:, 1])
    assert not torch.allclose(v[0, 2], v[1, 2])                             # per sample
    assert torch.allclose(d[:, 1, 0], v[:, 2, 0])                           # DINO's future frame: the window's end
    v2, _ = m._predict_joint_noise_unified_impl(latents_video=lv, latents_dino=ld)
    assert torch.allclose(v2, ref_v) and m._cmd_add is None                 # no command: as released


def test_lora_off_restores_scaling():
    m = torch.nn.Linear(2, 2)
    m.lora_scaling = 2.0
    with cond.lora_off(m):
        assert m.lora_scaling == 0.0
    assert m.lora_scaling == 2.0


def test_moves_command_matches_command_features_for_one_move():
    from vlmrl.flexpi.server import VLM_TO_WORLD
    fp = _fp()
    T = np.arange(10) * 4
    st = np.zeros((10, 8))
    st[:, 6] = 0.039                                       # open
    moves = np.array([[6.0, 0.0, 0.0, -1.0], [0.0, 3.0, 0.0, 0.0]])
    one = cond.moves_command(fp, st, T, moves, np.array([40, 80]))          # the first move lasts the whole window
    disp = VLM_TO_WORLD @ np.array([0.06, 0.0, 0.0])
    from vlmrl.flexpi.steer import steps_for
    ref = cond.command_features(fp, disp[None], [steps_for(0.06)], [1.0])[0]
    assert np.allclose(one, ref, atol=1e-5)
    st[:, 1] = np.arange(10) * 0.005                       # the hand really moved +y 0.5 cm per frame
    two = cond.moves_command(fp, st, T, moves, np.array([20, 60]))          # the second move starts at step 20
    d2 = VLM_TO_WORLD @ np.array([0.0, 0.03, 0.0])
    want = np.array([0.0, 20 / 4 * 0.005, 0.0]) + d2 * min(1.0, 12 / steps_for(0.03))
    assert np.allclose(two[1, :3] * cond.SCALE, want, atol=1e-5)
    assert np.allclose(two[:, 6], [1.0, 1.0])              # closed by the first move, kept by the second
