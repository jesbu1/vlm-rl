"""Imagine, then act (vlmrl/flexpi/imagine.py) on CPU with a toy joint model in place of Flex-π: its action expert is
an inverse-dynamics model of the visual future (the chunk's displacement is read off the future latents), so
guidance on the future must move the acted chunk toward the command."""
from types import SimpleNamespace

import numpy as np
import torch

from vlmrl.flexpi.imagine import Guide, act, clamp, idm_displacement, imagine, joint, latent_shapes
from vlmrl.flexpi.steer import GAIN, ActionCodec, Steer, displacement

D, H = 32, 16
SIG = 0.1
CODEC = ActionCodec(mean=np.zeros(7), std=np.ones(7), channels=[0, 1, 2, 3, 4, 5, 18])


class _Sched:
    num_train_timesteps = 1000

    def __init__(self, shift):
        self.shift = shift

    def build_inference_schedule(self, n, device, dtype):
        u = torch.linspace(1.0, 0.0, n + 1)
        s = self.shift * u / (1 + (self.shift - 1) * u)
        return (s[:-1] * 1000).to(dtype), (s[1:] - s[:-1]).to(dtype)


class ToyFP:
    """Visual latents v [B, 4, 3, 2, 2] (d, p alike) distributed N(0, SIG^2) (the video expert is their exact
    denoiser); the future's 'hand displacement' is the mean of channels 0-2 of the last video frame; the action
    expert's clean estimate puts the displacement of the future's posterior mean into the xyz channels."""

    def __init__(self):
        self.device, self.horizon, self.codec = "cpu", H, CODEC
        self.gen = torch.Generator().manual_seed(0)
        self.cfg = SimpleNamespace(data=SimpleNamespace(train=SimpleNamespace(num_frames=33, action_video_freq_ratio=4)))
        m = SimpleNamespace(joint_video=False, joint_dino=False, joint_pointmap=False, dino_temporal_stride=2,
                            vae=SimpleNamespace(temporal_downsample_factor=4),
                            action_expert=SimpleNamespace(action_dim=D),
                            infer_video_scheduler=_Sched(6.0), infer_dino_scheduler=_Sched(6.0),
                            infer_pointmap_scheduler=_Sched(6.0), infer_action_scheduler=_Sched(1.0))
        m._zero_padded_action = lambda z: z
        m.mot = torch.nn.Linear(1, 1)
        self.model = m
        self.seen_joint = []

    def readout(self, v):
        return v[:, 0:3, -1].mean((-1, -2))                       # [B, 3] "metres"

    def _joint_velocity(self, x, t, anc):
        m = self.model
        self.seen_joint.append(m.joint_video and m.joint_dino and m.joint_pointmap)
        out = []
        for k in ("v", "d", "p"):
            s = (t[k].float() / 1000).view(-1, 1, 1, 1, 1).clamp(min=1e-3)
            c = (1 - s) * SIG ** 2 / ((1 - s) ** 2 * SIG ** 2 + s ** 2)
            out.append((x[k].float() - c * x[k].float()) / s)      # the exact denoiser of N(0, SIG^2) latents
        s_v = (t["v"].float() / 1000).view(-1, 1)
        s_a = (t["a"].float() / 1000).view(-1, 1, 1).clamp(min=1e-3)
        c = (1 - s_v) * SIG ** 2 / ((1 - s_v) ** 2 * SIG ** 2 + s_v ** 2)          # reads the future's posterior mean
        read = self.readout(c.view(-1, 1, 1, 1, 1) * x["v"].float()) / torch.as_tensor(GAIN, dtype=torch.float32) / H
        a0 = torch.zeros_like(x["a"], dtype=torch.float32)
        a0[..., 0:3] = read[:, None, :]
        out.append((x["a"].float() - a0) / s_a)
        return tuple(out)

    def sigmas(self, steps=None):
        ts, _ = self.model.infer_action_scheduler.build_inference_schedule(steps or 4, "cpu", torch.float32)
        return [float(t) / 1000 for t in ts] + [0.0]

    def to_env(self, z, binarize=True):
        return self.codec.to_env(z).numpy()


def _anc(B):
    z = torch.zeros(B, 4, 1, 2, 2)
    return {"v": z, "d": z.clone(), "p": z.clone(), "context": torch.zeros(B, 1, 1), "cmask": torch.ones(B, 1)}


def test_shapes_and_clamp():
    fp, anc = ToyFP(), _anc(2)
    shp = latent_shapes(fp, anc)
    assert shp["v"] == (2, 4, 3, 2, 2) and shp["d"] == (2, 4, 2, 2, 2)
    x = clamp(anc, {k: torch.ones(shp[k]) for k in ("v", "d", "p")})
    assert torch.all(x["v"][:, :, 0] == 0) and torch.all(x["v"][:, :, 1:] == 1)


def test_act_reads_the_future_in_the_joint_regime():
    fp = ToyFP()
    anc = _anc(2)
    fut = {k: torch.zeros(latent_shapes(fp, anc)[k]) for k in ("v", "d", "p")}
    want = np.array([[0.05, 0.0, 0.0], [0.0, -0.03, 0.02]])
    fut["v"][:, 0:3, -1] = torch.as_tensor(want, dtype=torch.float32)[:, :, None, None]
    ch = act(fp, anc, fut, s_vis=0.0)
    got = (ch[:, :, :3] * GAIN).sum(1)
    assert np.allclose(got, want, atol=1e-3)
    assert all(fp.seen_joint) and not fp.model.joint_video        # the regime is restored afterwards
    prior = act(fp, anc, fut, s_vis=1.0)                           # no future: the prior (no motion)
    assert np.abs((prior[:, :, :3] * GAIN).sum(1)).max() < 1e-3
    tr = act(fp, anc, fut, 0.0, steer=Steer(disp=np.zeros((2, 3)), n=np.array([H, H]), method="project", seg=None))
    assert np.abs(displacement(torch.as_tensor(tr), [H, H]).numpy()).max() < 1e-3


def test_guidance_moves_the_imagined_future_toward_the_command():
    fp = ToyFP()
    anc = _anc(2)
    cmd = np.array([[0.06, 0.0, 0.0], [0.0, 0.0, -0.04]])
    free = fp.readout(imagine(fp, anc, steps=6)["v"].float()).numpy()          # its own future
    log = []
    x = imagine(fp, anc, steps=6, guide=Guide(disp=cmd, n=np.array([H, H]), scale=0.5, iters=2, until=0.0), log=log)
    end = fp.readout(x["v"].float()).numpy()
    assert np.linalg.norm(end - cmd, axis=1).max() < 0.5 * np.linalg.norm(free - cmd, axis=1).min()
    assert log[-1].max() < log[0].max()
    ch = act(fp, anc, x, 0.0)                                      # and the action expert acts on it
    assert np.allclose((ch[:, :, :3] * GAIN).sum(1), end, atol=1e-3)
    assert torch.all(x["v"][:, :, 0] == 0)                         # the observation stays


def test_idm_displacement_counts_the_first_n_steps():
    fp = ToyFP()
    a = torch.zeros(1, H, 7)
    a[0, :, 0] = 1.0
    a[0, :, 6] = -1.0
    z = CODEC.from_env(a, like=torch.zeros(1, H, D))
    assert np.isclose(float(idm_displacement(fp, z, [4])[0, 0]), 4 * GAIN[0], atol=1e-6)
    with joint(fp.model):
        assert fp.model.joint_dino
    assert not fp.model.joint_dino
