"""Cosmos3-Edge on LIBERO (vlmrl/cosmos): action rows, canvases, the branch-group format and the probe's scores, on
CPU without the model or the simulator."""
import numpy as np
import pytest

from vlmrl.cosmos import actions as A
from vlmrl.cosmos import metrics as M
from vlmrl.cosmos.canvas import LAYOUTS, compose, split
from vlmrl.cosmos.data import Group, save_group


def _quat_x180():
    return np.array([1.0, 0.0, 0.0, 0.0])                      # xyzw: 180 degrees about x (LIBERO's hand down)


def test_quat_to_matrix():
    assert np.allclose(A.quat_xyzw_to_mat(np.array([0, 0, 0, 1.0])), np.eye(3))
    s = np.sqrt(0.5)
    assert np.allclose(A.quat_xyzw_to_mat(np.array([0, 0, s, s])), A.rot_z(90))
    assert np.allclose(A.quat_xyzw_to_mat(_quat_x180()), np.diag([1, -1, -1]))


def test_resample_15fps_from_20hz():
    T = 44
    pos = np.c_[np.arange(T + 1) * 0.01, np.zeros((T + 1, 2))]
    quat = np.tile([0, 0, 0, 1.0], (T + 1, 1))
    steps = A.frame_steps(33)
    assert np.isclose(steps[3], 4.0) and np.isclose(steps[32], 32 * 4 / 3)
    p, R = A.resample(pos, quat, steps)
    assert np.allclose(p[:, 0], np.minimum(steps, T) * 0.01)
    assert np.allclose(R, np.eye(3))


def test_framewise_deltas_local_translation_and_rot6d():
    pos = np.array([[0, 0, 0], [0.01, 0, 0]], np.float64)
    R = np.stack([np.eye(3), A.rot_z(10)])
    d = A.framewise_deltas(pos, R)
    assert np.allclose(d[0, :3], [0.01, 0, 0])
    Rd = A.rot_z(10)
    assert np.allclose(d[0, 3:6], Rd[:, 0]) and np.allclose(d[0, 6:9], Rd[:, 1])
    # in a rotated frame the translation is expressed in the previous pose's axes
    R2 = np.stack([A.rot_z(90), A.rot_z(90)])
    assert np.allclose(A.framewise_deltas(pos, R2)[0, :3], [0, -0.01, 0])


def test_droid_rows_still_and_moving():
    T = 44
    quat = np.tile(_quat_x180(), (T + 1, 1))
    still = A.droid_rows(np.zeros((T + 1, 3)), quat, -np.ones(T), 32)
    assert still.shape == (32, 10) and still.dtype == np.float32
    assert np.allclose(still[:, :3], A.normalize(np.zeros(10))[:3], atol=1e-5)
    assert np.allclose(still[:, 9], 1.0)                                   # open -> 1 -> normalized 1
    assert np.allclose(still[:, 3], 1.0) and np.allclose(still[:, 7], 1.0)  # identity rotation's diagonal at q99
    closed = A.droid_rows(np.zeros((T + 1, 3)), quat, np.ones(T), 32)
    assert np.allclose(closed[:, 9], -1.0)
    flipped = A.droid_rows(np.zeros((T + 1, 3)), quat, np.ones(T), 32, open_is=0.0)
    assert np.allclose(flipped[:, 9], 1.0)
    # +x world at 0.6 cm / native step = 0.8 cm per 15 fps frame; hand frame (no link8 turn), hand pointing down:
    # local = (R_hand @ TO_OPENCV)^T dp
    pos = np.c_[np.arange(T + 1) * 0.006, np.zeros((T + 1, 2))]
    raw = A.denormalize(A.droid_rows(pos, quat, -np.ones(T), 32, frame="hand", clamp=False))
    F = np.diag([1, -1, -1]) @ A.TO_OPENCV
    assert np.allclose(raw[:, :3], (F.T @ np.array([0.008, 0, 0]))[None], atol=1e-6)
    raw8 = A.denormalize(A.droid_rows(pos, quat, -np.ones(T), 32, frame="link8", clamp=False))
    F8 = np.diag([1, -1, -1]) @ A.rot_z(45) @ A.TO_OPENCV
    assert np.allclose(raw8[:, :3], (F8.T @ np.array([0.008, 0, 0]))[None], atol=1e-6)
    assert len(A.chunks(raw8)) == 2 and A.chunks(raw8)[1].shape == (16, 10)


def test_droid_rows_gripper_follows_the_executing_step():
    T = 44
    g = -np.ones(T)
    g[20:] = 1.0                                                           # close from native step 20
    rows = A.droid_rows(np.zeros((T + 1, 3)), np.tile(_quat_x180(), (T + 1, 1)), g, 32)
    steps = A.frame_steps(33)[:-1]
    assert np.allclose(rows[:, 9], np.where(np.floor(steps + 1e-6) >= 20, -1.0, 1.0))


@pytest.mark.parametrize("name", sorted(LAYOUTS))
def test_canvas_roundtrip(name):
    lay = LAYOUTS[name]
    assert lay.width % 16 == 0 and lay.height % 16 == 0
    rng = np.random.default_rng(0)
    views = {s.camera: rng.integers(0, 255, (s.h, s.w, 3), dtype=np.uint8) for s in lay.slots}
    c = compose(lay, views)
    assert c.shape == (lay.height, lay.width, 3)
    back = split(lay, c)
    assert all(np.array_equal(back[k], views[k]) for k in views)


def test_own_closer_and_top1():
    D = np.array([[0.0, 1.0, 2.0], [1.0, 0.5, 0.2], [3.0, 3.0, 3.0]])
    oc, n = M.own_closer(D)
    assert n == 6 and np.isclose(oc, (2 + 1 + 1) / 6)                     # row 2 is all ties
    assert np.isclose(M.own_closer(D, rows=[0])[0], 1.0)
    assert np.isclose(M.top1(D)[0], 1 / 3)                                # rows 1, 2 miss
    imag = [np.zeros((4, 4, 3)), np.ones((4, 4, 3))]
    real = [np.zeros((4, 4, 3)), np.full((4, 4, 3), 3.0)]
    assert M.spread(imag, real) == (1.0, 3.0)
    assert M.psnr(np.zeros((2, 2)), np.zeros((2, 2))) == 99.0


class _Rec:
    def __init__(self, K_obj, N, F, slots, seed):
        r = np.random.default_rng(seed)
        self.pos = list(r.normal(size=(N + 1, 3)))
        self.quat = list(np.tile([0, 0, 0, 1.0], (N + 1, 1)))
        self.fingers = list(r.normal(size=(N + 1, 2)))
        obj = np.zeros((N + 1, K_obj, 3))
        obj[-1, 0] = [0.02 * seed, 0, 0]                                   # branch `seed` moves object 0 by 2*seed cm
        self.objects = list(obj)
        self.actions = list(r.normal(size=(N, 7)))
        self.grip = list(-np.ones(N))
        from vlmrl.cosmos.data import encode_jpeg
        self.frames = {k: [encode_jpeg(np.full((h, w, 3), 10 * f, np.uint8)) for f in range(F)]
                       for k, (_, w, h) in slots.items()}
        self.px = {k: list(r.random((F, 1 + K_obj, 2))) for k in slots}
        self.success = False


def test_group_roundtrip(tmp_path):
    slots = {"agentview_32x16": ("agentview", 32, 16)}
    recs = [_Rec(2, 8, 3, slots, s) for s in range(3)]
    p = save_group(str(tmp_path / "g.npz"), recs, names=["a", "b"], goal=("a", "b"), kinds=["expert", "random", "turn"],
                   targets=np.zeros((3, 3)), grips=[-1, -1, 1], slots=slots, frame_every=4,
                   meta={"split": "train", "suite": "libero_spatial", "task_id": 3, "instruction": "do it"})
    g = Group.load(p)
    assert g.K == 3 and g.steps == 8 and g.meta["task_id"] == 3 and g.meta["instruction"] == "do it"
    fr = g.frames("agentview_32x16")
    assert fr.shape == (3, 3, 16, 32, 3) and abs(int(fr[1, 2].mean()) - 20) <= 2
    assert list(g.frame_steps) == [0, 4, 8]
    assert g.contact().tolist() == [False, True, True]                      # 0, 2 and 4 cm
    assert g.contact(0.03).tolist() == [False, False, True]
    assert g.moved_object().tolist()[2] == 0


def test_fit_frame_recovers_rotation_and_scale():
    rng = np.random.default_rng(0)
    d = rng.normal(size=(200, 3))
    M = A.rot_z(45) @ A.TO_OPENCV
    pred = 0.7 * d @ M + 0.001 * rng.normal(size=(200, 3))
    Mf, s, r2 = A.fit_frame(pred, d)
    assert np.allclose(Mf, M, atol=1e-2) and abs(s - 0.7) < 1e-2 and r2 > 0.99
    assert np.allclose(A.FRAMES["fit"] @ A.FRAMES["fit"].T, np.eye(3), atol=1e-6)   # a rotation
    T = 44
    quat = np.tile(_quat_x180(), (T + 1, 1))
    pos = np.c_[np.arange(T + 1) * 0.006, np.zeros((T + 1, 2))]
    half = A.denormalize(A.droid_rows(pos, quat, -np.ones(T), 32, frame="fit", scale=0.5, clamp=False))
    full = A.denormalize(A.droid_rows(pos, quat, -np.ones(T), 32, frame="fit", clamp=False))
    assert np.allclose(half[:, :3], 0.5 * full[:, :3], atol=1e-6)


def _probe_module():
    import importlib.util
    import os
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "cosmos_probe.py")
    spec = importlib.util.spec_from_file_location("cosmos_probe", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_probe_aggregate_pools_pairs_and_contact_rows():
    P = _probe_module()
    D_good = (1 - np.eye(3)).tolist()                                       # own always closest
    D_bad = np.eye(3).tolist()                                              # own always farthest

    def rec(split, D, contact):
        per = {"D": {"dino": D, "psnr": (-np.asarray(D)).tolist()}, "start": {"psnr": [20.0] * 3},
               "spread_imag": 2.0, "spread_real": 4.0}
        return {"split": split, "K": 3, "contact": contact, "views": {"agentview": {"10": per}}}

    agg = P.aggregate([rec("train", D_good, [True, False, False]), rec("pro", D_bad, [False, False, True])], [10])
    a = agg["all"]["agentview/dino/f10"]
    assert a["n"] == 12 and np.isclose(a["own"], 0.5)
    assert np.isclose(a["own_contact"], 0.5) and a["n_contact"] == 4
    assert np.isclose(agg["train"]["agentview/dino/f10"]["own"], 1.0)
    assert np.isclose(agg["train"]["agentview/psnr/f10"]["own"], 1.0)     # psnr: higher is closer
    assert agg["train"]["agentview/spread/f10"] == {"imag": 2.0, "real": 4.0}
