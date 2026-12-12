"""Flex-π steering math (vlmrl/flexpi/steer.py) and the LIBERO move helpers on CPU, with a toy velocity field in place
of the model (Flex-π itself is not needed)."""
import numpy as np
import torch

from vlmrl.flexpi.libero_sim import _rdp, waypoints
from vlmrl.flexpi.steer import (ActionCodec, Steer, _guide, displacement, project_env, sample_chunks, segment_error,
                                steps_for, straight_env)

D, H = 32, 16
CH = [0, 1, 2, 3, 4, 5, 18]
CODEC = ActionCodec(mean=np.array([0.05, 0.06, -0.14, 0, 0.01, 0.05, 0.7]), std=np.array([0.3, 0.35, 0.4, 0.05, 0.07, 0.11, 0.46]),
                    channels=CH)


def _toy(c: torch.Tensor, alpha: float = 1.0):
    """A velocity field whose clean estimate is ``alpha * c + (1 - alpha) * x``; with alpha = 1 its flow ends at ``c``
    from any noise."""
    return lambda x, s: alpha * (x.float() - c) / max(s, 1e-6)


def _policy_chunk(B=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.zeros(B, H, 7)
    a[..., :3] = 0.3 * torch.randn(B, H, 3, generator=g)
    a[..., 3:6] = 0.05 * torch.randn(B, H, 3, generator=g)
    a[..., 6] = -1.0
    return CODEC.from_env(a, like=torch.zeros(B, H, D))


def test_codec_roundtrip_and_gripper_convention():
    a = torch.tensor([[[0.1, -0.2, 0.3, 0.01, 0.0, -0.02, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]]])
    z = CODEC.from_env(a, like=torch.zeros(1, 2, D))
    assert torch.allclose(CODEC.to_env(z), a, atol=1e-5)
    raw_grip = z[..., 18] * CODEC.std[6] + CODEC.mean[6]           # the model's raw gripper: 1 open, 0 close
    assert torch.allclose(raw_grip, torch.tensor([[0.0, 1.0]]), atol=1e-5)
    assert torch.all(z[..., 6:18] == 0)                            # padding untouched


def test_project_hits_the_displacement_and_respects_limits():
    a = CODEC.to_env(_policy_chunk())
    disp = np.array([[0.05, -0.03, 0.02], [0.0, 0.12, 0.0]])        # the second needs near-saturated steps
    n = np.array([8, 14])
    p = project_env(a, disp, n, grip=np.array([1.0, -1.0]))
    got = displacement(p, n).numpy()
    assert np.allclose(got[0], disp[0], atol=1e-4)
    assert p[..., :3].abs().max() <= 1.0 + 1e-6
    assert np.allclose(got[1], disp[1], atol=1e-4)
    assert np.allclose(project_env(a, [[0, 0.5, 0], [0, 0, 0]], [16, 4])[0, :, 1], 1.0)   # infeasible: saturates
    assert torch.all(p[0, :, 6] == 1.0) and torch.all(p[1, :, 6] == -1.0)
    assert torch.allclose(p[:, :, 3:6], a[:, :, 3:6])               # rotations stay the model's
    assert torch.allclose(p[0, 8:, :3], a[0, 8:, :3])               # steps after n untouched


def test_project_paces_the_move_per_segment():
    a = CODEC.to_env(_policy_chunk())
    disp, n = np.array([[0.08, 0.0, -0.04], [0.0, 0.05, 0.0]]), np.array([16, 12])
    p = project_env(a, disp, n, seg=8)
    assert np.allclose(displacement(p, [8, 8]).numpy(), disp * np.array([[0.5], [8 / 12]]), atol=1e-4)
    assert np.allclose(displacement(p, n).numpy(), disp, atol=1e-4)
    assert segment_error(p, disp, n, seg=8).abs().max() < 1e-4


def test_sampler_methods_on_a_toy_model():
    c = _policy_chunk()
    noise = torch.randn(c.shape, generator=torch.Generator().manual_seed(1))
    sig = [1.0, 0.75, 0.5, 0.25, 0.0]
    pol = sample_chunks(_toy(c), CODEC, noise, sig)
    assert torch.allclose(pol, c, atol=1e-4)                        # no steering: the model's chunk
    disp, n = np.array([[0.06, 0.0, -0.02], [-0.04, 0.05, 0.03]]), np.array([10, 12])
    base = np.linalg.norm(displacement(CODEC.to_env(c), n).numpy() - disp, axis=1)
    for method, tol in (("project", 1e-3), ("sdedit_project", 1e-3), ("guide", 0.1 * base.min())):
        out = CODEC.to_env(sample_chunks(_toy(c, 0.5), CODEC, noise, sig, Steer(disp, n, np.array([-1.0, 1.0]), method)))
        err = np.linalg.norm(displacement(out, n).numpy() - disp, axis=1)
        assert np.all(err < tol), (method, err)                     # projected exactly / guided close
        assert torch.all(out[1, :, 6] == 1.0)
    half = lambda st: np.linalg.norm(displacement(CODEC.to_env(sample_chunks(_toy(c, 0.5), CODEC, noise, sig, st)), n)
                                     .numpy() - disp, axis=1)
    assert np.all(half(Steer(disp, n, None, "sdedit", strength=0.5)) < half(None))   # starts from the straight line
    toy = _toy(c, alpha=0.5)                                        # the estimate depends on x: gradients flow
    x1 = _guide(toy, CODEC, noise, 0.75, Steer(disp, n, None, "guide", guide_iters=3))
    err = lambda x: np.linalg.norm(displacement(CODEC.to_env(x - 0.75 * toy(x, 0.75)), n).numpy() - disp)
    assert err(x1) < 0.5 * err(noise)


def test_straight_and_steps():
    a = straight_env([[0.1, 0.0, -0.05]], [20], 32, grip=[1.0])
    assert np.allclose(displacement(torch.as_tensor(a), [20]).numpy(), [[0.1, 0.0, -0.05]], atol=1e-5)
    assert np.all(a[0, 20:, :3] == 0) and np.all(a[..., 6] == 1.0) and np.all(a[..., 3:6] == 0)
    assert list(steps_for([0.0, 0.03, 0.5])) == [4, 5, 32]


def test_waypoints_from_a_demo_path():
    t = np.linspace(0, 1, 50)[:, None]
    ee = np.r_[np.c_[t * 0.2, 0 * t, 1 - 0 * t], np.c_[0.2 + 0 * t, t * 0.1, 1 - 0.1 * t]]   # an L-shaped path
    grip = np.r_[-np.ones(50), np.ones(50)]
    wps = waypoints(ee, grip, tol=0.01)
    assert [g for _, g in wps] == [-1.0, 1.0, 1.0]
    assert np.allclose(wps[0][0], ee[49]) and np.allclose(wps[1][0], ee[50]) and np.allclose(wps[-1][0], ee[-1])
    assert _rdp(ee[:50], 0.01) == [0, 49]
