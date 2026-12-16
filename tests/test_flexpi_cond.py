"""Command-conditioned imagination (vlmrl/flexpi/cond.py): features and the timestep-embedding hook, on a toy model."""
from types import SimpleNamespace

import numpy as np
import torch

from vlmrl.flexpi import cond


class _Toy(torch.nn.Module):
    """A model whose joint forward returns the timestep embeddings of its video and DINO tokens, and its video and
    pointmap tokens (zero before conditioning)."""

    def __init__(self):
        super().__init__()
        self.video_expert = torch.nn.Module()
        self.video_expert.hidden_dim, self.video_expert.patch_size = 8, (1, 2, 2)
        self.video_expert.time_embedding = torch.nn.Linear(4, 8)
        self.video_expert.pre_dit = lambda x: {"tokens": torch.zeros(x.shape[0], x.shape[2] * (x.shape[3] // 2) *
                                                                     (x.shape[4] // 2), 8)}
        self.mot = torch.nn.Linear(1, 1)

    def _embed_pointmap(self, p):
        return torch.zeros(p.shape[0], p.shape[2] * (p.shape[3] // 2) * (p.shape[4] // 2), 8), 4, {}

    def _predict_joint_noise_unified_impl(self, latents_video, latents_dino, **kw):
        B, _, lt, h, w = latents_video.shape
        te = self.video_expert.time_embedding
        v = te(torch.ones(B * lt * (h // 2) * (w // 2), 4)).reshape(B, lt, -1, 8)
        d = te(torch.ones(B * latents_dino.shape[2] * latents_dino.shape[3], 4)).reshape(B, latents_dino.shape[2], -1, 8)
        tok = self.video_expert.pre_dit(latents_video)["tokens"]
        ptok = self._embed_pointmap(latents_video)[0]
        return v, d, tok, ptok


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
    ref_v, ref_d, _, _ = base(latents_video=lv, latents_dino=ld)
    cond.enable_command_conditioning(m, device="cpu")
    c = torch.as_tensor(cond.command_features(_fp(), [[0.1, 0, 0], [0, 0, 0.05]], [32, 32], [1, -1]))
    v, d, _, _ = m._predict_joint_noise_unified_impl(latents_video=lv, latents_dino=ld, cmd=c)
    assert torch.allclose(v, ref_v) and torch.allclose(d, ref_d)            # zero-initialised: as released
    torch.nn.init.normal_(m.video_expert.cmd_embed.net[-1].weight)
    v, d, _, _ = m._predict_joint_noise_unified_impl(latents_video=lv, latents_dino=ld, cmd=c)
    assert torch.allclose(v[:, 0], ref_v[:, 0]) and torch.allclose(d[:, 0], ref_d[:, 0])      # the observation
    assert not torch.allclose(v[:, 1:], ref_v[:, 1:]) and not torch.allclose(d[:, 1], ref_d[:, 1])
    assert not torch.allclose(v[0, 2], v[1, 2])                             # per sample
    assert torch.allclose(d[:, 1, 0], v[:, 2, 0])                           # DINO's future frame: the window's end
    v2, _, _, _ = m._predict_joint_noise_unified_impl(latents_video=lv, latents_dino=ld)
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


def test_command_maps_reach_future_video_and_pointmap_tokens():
    m = _Toy()
    cond.enable_command_conditioning(m, device="cpu")
    lv, ld = torch.zeros(2, 3, 3, 4, 4), torch.zeros(2, 5, 2, 6, 1)
    maps = torch.zeros(2, 2, 3, 4, 4)
    maps[0, 1, 0, 2, 2] = 1.0                                # one blob: sample 0, future frame 2, token (1, 1)
    torch.nn.init.normal_(m.video_expert.cmd_map_embed.net[-1].weight)
    _, _, tok, ptok = m._predict_joint_noise_unified_impl(latents_video=lv, latents_dino=ld,
                                                          cmd={"feat": None, "maps": maps})
    tok = tok.reshape(2, 3, 2, 2, 8)
    assert torch.allclose(tok[:, 0], torch.zeros_like(tok[:, 0]))                  # the observation untouched
    base = tok[1, 2, 0, 0]                                                           # an empty map's addend
    assert torch.allclose(tok[1, 1:], base.expand(2, 2, 2, 8))                     # an empty map: the same everywhere
    assert not torch.allclose(tok[0, 2, 1, 1], base) and torch.allclose(tok[0, 2, 0, 0], base)
    assert torch.allclose(ptok.reshape(2, 3, 2, 2, 8), tok)                          # pointmap tokens alike
    _, _, tok0, _ = m._predict_joint_noise_unified_impl(latents_video=lv, latents_dino=ld)
    assert torch.allclose(tok0, torch.zeros_like(tok0))


def test_command_images_put_the_blob_where_the_camera_sees_the_target():
    from vlmrl.flexpi.command import project
    T = np.eye(4)
    T[:3, :3] = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])                 # looking down from 1 m
    T[:3, 3] = [0.0, 0.0, 1.0]
    K = np.array([[200.0, 0, 64], [0, 200.0, 64], [0, 0, 1]])
    cams = {"K": K, "cam_to_world": T, "K_wrist": K, "eef_to_wrist": T @ np.diag([1, 1, 1, 1.0]), "size": 128}
    cams["eef_to_wrist"] = np.eye(4)
    cams["eef_to_wrist"][:3, :3] = T[:3, :3]
    hand, target = np.array([0.0, 0.0, 0.3]), np.array([0.1, 0.05, 0.0])
    a, w = cond.command_images(cams, hand, np.eye(3), target[None], np.array([1.0]), sigma=2.0)
    u, v = project(target[None], K, T)[0]
    r, c = np.unravel_index(np.argmax(a[0, :, :, 0]), a.shape[1:3])
    assert abs(r - v) <= 1 and abs(c - (127 - u)) <= 1                              # stored: the upright view mirrored
    assert a[0, :, :, 2].max() == a[0, :, :, 0].max()                                # closed: blue = red
    r, c = np.unravel_index(np.argmax(a[0, :, :, 1]), a.shape[1:3])
    hu, hv = project(hand[None], K, T)[0]
    assert abs(r - hv) <= 1 and abs(c - (127 - hu)) <= 1                            # green: the hand now
    assert w[0, :, :, 0].max() > 0                                                   # the wrist camera sees it too


class _ToyT(torch.nn.Module):
    """A model whose joint forward returns [B, D, T, S] timestep embeddings of its video tokens (Flex-π's layout:
    frames on dim 2) and the frame count it saw."""

    def __init__(self):
        super().__init__()
        self.video_expert = torch.nn.Module()
        self.video_expert.hidden_dim, self.video_expert.patch_size, self.video_expert.freq_dim = 8, (1, 2, 2), 4
        self.video_expert.time_embedding = torch.nn.Linear(4, 8)
        self.video_expert.pre_dit = lambda x: {"tokens": torch.zeros(x.shape[0], 1, 8)}
        self.mot = torch.nn.Linear(1, 1)
        self.seen = []

    def _embed_pointmap(self, p):
        return torch.zeros(1, 1, 8), 1, {}

    def _predict_joint_noise_unified_impl(self, latents_video, latents_dino, **kw):
        B, _, lt, h, w = latents_video.shape
        self.seen.append(lt)
        t = cond._sinusoid(4, torch.full((B * lt * (h // 2) * (w // 2),), 500.0))
        v = self.video_expert.time_embedding(t).reshape(B, lt, -1, 8).permute(0, 3, 1, 2)
        return v, latents_dino


def test_goal_slot_is_one_more_clean_frame():
    m = _ToyT()
    base = m._predict_joint_noise_unified_impl
    lv, ld = torch.zeros(2, 3, 3, 4, 4), torch.zeros(2, 5, 2, 6, 1)
    ref, _ = base(latents_video=lv, latents_dino=ld)
    cond.enable_command_conditioning(m, device="cpu")
    v, _ = m._predict_joint_noise_unified_impl(latents_video=lv, latents_dino=ld,
                                               cmd={"feat": None, "maps": None, "goal": torch.ones(2, 3, 1, 4, 4)})
    assert m.seen[-1] == 4 and v.shape == ref.shape          # the model saw one more frame; the window comes back
    assert torch.allclose(v, ref)                            # the window's tokens: their own timesteps
    full = cond._sinusoid(4, torch.zeros(1))                 # the goal's tokens get t = 0
    e0 = m.video_expert.time_embedding(full)[0]
    hooked = {}
    m.video_expert.time_embedding.register_forward_hook(lambda mod, i, o: hooked.setdefault("o", []).append(o.detach()))
    m._predict_joint_noise_unified_impl(latents_video=lv, latents_dino=ld,
                                        cmd={"feat": None, "maps": None, "goal": torch.ones(2, 3, 1, 4, 4)})
    rows = max(hooked["o"], key=len).reshape(2, 4, 4, 8)
    assert torch.allclose(rows[:, -1], e0.expand(2, 4, 8)) and not torch.allclose(rows[:, 0], e0.expand(2, 4, 8))


def test_marked_paints_a_disc():
    img = np.zeros((16, 16, 3), np.uint8)
    heat = np.zeros((16, 16), np.uint8)
    heat[8, 8] = 255
    out = cond.marked(img, heat, closed=0.0)
    assert tuple(out[8, 8]) == (255, 40, 0) and out[0, 0].sum() == 0
    assert tuple(cond.marked(img, heat, closed=1.0)[8, 8]) == (0, 60, 255)
