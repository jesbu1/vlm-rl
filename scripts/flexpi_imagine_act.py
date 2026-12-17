"""Imagine, then act (``vlmrl.flexpi.imagine``) on counterfactual branches: does Flex-π's action expert read the
future it is shown, and can a command be put into the imagined future?

Runs in Flex-π's environment with this repo on PYTHONPATH. Data: ``scripts/flexpi_collect.py --branch`` groups (the
same recorded state followed by K different moves; frames every 4 steps). The first 32 steps of each branch from the
shared first frame are the window; its real outcome is the branch's frames and hand path.

* ``idm``: the action expert acting on each branch's *real* future (VAE / DINOv3 / pointmap latents of the recorded
  frames) held at noise level ``--levels`` (1 = no future: the policy's prior). The acted chunk's hand displacement
  (``GAIN``) against its own branch's real displacement and the other branches' (own closer: an inverse-dynamics
  model; chance otherwise).
* ``steer``: for each branch, the future imagined toward its real displacement (classifier guidance, ``--scales``;
  0 = unguided), then acted on. The imagined frames against every branch's real frames (PSNR, own vs the others), the
  hand readout of the imagined last frame (``--readout``, ``scripts/flexpi_imagine_probe.py train-readout``) against
  every branch's real end, and the acted chunk's displacement against the command.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import time

import numpy as np
import torch

from vlmrl.flexpi.steer import GAIN


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def groups(paths, every: int = 1, first: int = 0, limit: int | None = None) -> list[list[str]]:
    """Branch files grouped by start state (their directory and ``group``), every ``every``-th group from the
    ``first``."""
    by = {}
    for p in sorted(paths):
        with np.load(p) as d:
            by.setdefault((os.path.dirname(os.path.abspath(p)), int(d["group"])), []).append(p)
    keys = sorted(by)[first::every]
    return [by[k] for k in keys[:limit]]


def psnr(x, y):
    m = np.mean((x.astype(np.float32) - y.astype(np.float32)) ** 2)
    return float(10 * np.log10(255.0 ** 2 / max(m, 1e-6)))


class Group:
    """One start state's branches: anchors, real futures (latents and composites), executed and real displacements."""

    def __init__(self, fp, W, paths, horizon: int):
        from vlmrl.flexpi.imagine import future_from_sample
        idx = [k for k, (i, f) in enumerate(W.index) if f == 0 and W.paths[i] in paths]
        self.n = len(idx)
        if self.n < 2:
            return
        anc, futs = [], []
        for k in idx:
            a, f = future_from_sample(fp, W.sample(k))
            anc.append(a)
            futs.append(f)
        self.anc = {k: torch.cat([a[k] for a in anc]) for k in anc[0]}
        self.fut = {k: torch.cat([f[k] for f in futs]) for k in futs[0]}
        self.disp_exec, self.disp_real, self.end, self.frames, self.meta, self.cmd = [], [], [], [], [], []
        self.state0, self.start_frames = [], []
        T = horizon // 4
        from vlmrl.flexpi.cond import moves_command, window_command
        for k in idx:
            i, _ = W.index[k]
            d = W._episode(i)
            self.cmd.append(moves_command(fp, d["state"], d["frame_t"], d["moves"], d["move_steps"]) if "moves" in d
                            else window_command(fp, d["state"]))           # as commanded / in hindsight
            self.state0.append(np.asarray(d["state"][0], np.float64))
            self.start_frames.append((d["agentview"][0], d["wrist"][0]))
            self.disp_exec.append((d["action"][:horizon, :3].astype(np.float64) * GAIN).sum(0))
            self.disp_real.append(d["state"][T, :3] - d["state"][0, :3])
            self.end.append(d["state"][T, :3].astype(np.float64))
            self.frames.append(np.stack([composite(fp, fp.inputs_from_frames(d["agentview"][j], d["wrist"][j], d["state"][j],
                                                                            d["depth_agentview"][j], d["depth_wrist"][j]))
                                         for j in range(T + 1)]))
            self.meta.append({"file": os.path.basename(W.paths[i]), "suite": str(d["suite"]), "task": int(d["task_id"]),
                              "branch": int(d["branch"])})
        self.disp_exec, self.disp_real, self.end = map(np.stack, (self.disp_exec, self.disp_real, self.end))
        self.cmd = torch.as_tensor(np.stack(self.cmd), dtype=torch.float32)


def composite(fp, inp) -> np.ndarray:
    x = inp["image"][0].float().clamp(-1, 1)
    return ((x + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()


def own_closer(pred: np.ndarray, truth: np.ndarray) -> list[float]:
    """For each row j: the share of other rows k whose truth is farther from pred[j] than truth[j] is."""
    out = []
    for j in range(len(pred)):
        own = np.linalg.norm(pred[j] - truth[j])
        oth = [np.linalg.norm(pred[j] - truth[k]) for k in range(len(pred)) if k != j]
        out.append(float(np.mean([own < o for o in oth])) if oth else float("nan"))
    return out


def _setup(a):
    from vlmrl.flexpi.runtime import FlexPi
    fp = FlexPi(a.repo, a.ckpt, intrinsics=a.intrinsics, seed=a.seed, adapter=a.adapter)
    if getattr(a, "cond", None):
        from vlmrl.flexpi import cond
        cond.load(fp.model, a.cond)
    gs = groups(glob.glob(os.path.join(a.data, "*.npz")), every=a.every, first=a.first, limit=a.groups)
    W = _load_script("flexpi_wm_train").Windows(fp, [p for g in gs for p in g])
    return fp, W, gs


def _write(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def cmd_idm(a):
    from vlmrl.flexpi.imagine import act
    fp, W, gs = _setup(a)
    for gi, paths in enumerate(gs):
        g = Group(fp, W, paths, fp.horizon)
        if g.n < 2:
            continue
        for s in a.levels:
            gen = torch.Generator().manual_seed(a.seed + gi)
            ch = act(fp, g.anc, g.fut, s_vis=s, gen=gen)
            disp = (ch[:, :, :3].astype(np.float64) * GAIN).sum(1)
            oc = own_closer(disp, g.disp_real)
            for j in range(g.n):
                rec = {**g.meta[j], "group": gi, "level": s, "own_closer": oc[j],
                       "err_cm": 100 * float(np.linalg.norm(disp[j] - g.disp_real[j])),
                       "err_exec_cm": 100 * float(np.linalg.norm(disp[j] - g.disp_exec[j])),
                       "cos": float(disp[j] @ g.disp_real[j] / (np.linalg.norm(disp[j]) * np.linalg.norm(g.disp_real[j]) + 1e-9)),
                       "real_cm": 100 * float(np.linalg.norm(g.disp_real[j])), "pred": disp[j].tolist(),
                       "real": g.disp_real[j].tolist(), "grip": float(ch[j, :, 6].mean())}
                _write(a.out, rec)
        print(f"group {gi + 1}/{len(gs)} done", flush=True)
    summarize(a.out, "level")


def cmd_steer(a):
    from vlmrl.flexpi.cond import load_cameras, make_cmd
    from vlmrl.flexpi.imagine import act, imagine, Guide
    from vlmrl.flexpi.runtime import split_views
    fp, W, gs = _setup(a)
    cams = load_cameras(a.cameras) if getattr(a, "cameras", None) else None
    readout = None
    if a.readout:
        readout = _load_script("flexpi_imagine_probe").Readout().cuda().eval()
        readout.load_state_dict(torch.load(a.readout, map_location="cuda"))
    ro = lambda fr: readout(torch.as_tensor(fr).cuda()).detach().cpu().numpy().astype(np.float64)
    for gi, paths in enumerate(gs):
        g = Group(fp, W, paths, fp.horizon)
        if g.n < 2:                                   # no other branch to compare with
            continue
        n = np.full(g.n, fp.horizon)
        real_ro = ro(np.stack([f[-1] for f in g.frames])) if readout is not None else None
        settings = [(sc, 1.0) for sc in a.scales] if not a.cond else [(0.0, w) for w in a.cfgs]
        for sc, w in settings:
            t0 = time.time()
            gen = torch.Generator().manual_seed(a.seed + gi)              # the same noise for every setting
            log = []
            anc = ({**g.anc, "cmd": make_cmd(fp, g.cmd.numpy(), a.cond_mode, cams, [m["suite"] for m in g.meta],
                                             np.stack(g.state0), frames=g.start_frames)} if a.cond else g.anc)
            guide = None if sc == 0 else Guide(disp=g.disp_real, n=n, scale=sc, iters=a.iters, until=a.until)
            with torch.no_grad() if guide is None else torch.enable_grad():
                x = imagine(fp, anc, steps=a.steps, guide=guide, gen=gen, log=log, cfg=w)
            ch = act(fp, anc, x, 0.0, gen=gen)
            frames = fp.decode(x["v"])
            sec = time.time() - t0
            disp = (ch[:, :, :3].astype(np.float64) * GAIN).sum(1)
            T = min(frames.shape[1], g.frames[0].shape[0])
            ps = {view: np.array([[np.mean([psnr(split_views(frames[j, t])[view], split_views(g.frames[k][t])[view])
                                            for t in range(1, T)]) for k in range(g.n)] for j in range(g.n)])
                  for view in ("agentview", "wrist")}
            hand = ro(frames[:, -1]) if readout is not None else None
            oc_act = own_closer(disp, g.disp_real)
            oc_hand = own_closer(hand, g.end) if hand is not None else [None] * g.n
            for j in range(g.n):
                others = [k for k in range(g.n) if k != j]
                rec = {**g.meta[j], "group": gi, "scale": sc if not a.cond else f"cfg{w}", "sec": sec / g.n,
                       "act_err_cm": 100 * float(np.linalg.norm(disp[j] - g.disp_real[j])), "act_own_closer": oc_act[j],
                       "hand_own_closer": oc_hand[j], "real_cm": 100 * float(np.linalg.norm(g.disp_real[j])),
                       "guide_err_cm_first": 100 * float(log[0][j]) if log else None,
                       "guide_err_cm_last": 100 * float(log[-1][j]) if log else None}
                for view in ps:
                    rec[f"psnr_{view}_own"] = float(ps[view][j, j])
                    rec[f"psnr_{view}_other"] = float(ps[view][j, others].mean())
                    rec[f"psnr_{view}_own_best"] = float(ps[view][j, j] > ps[view][j, others].max())
                if hand is not None:
                    rec["hand_err_cm"] = 100 * float(np.linalg.norm(hand[j] - g.end[j]))
                    rec["hand_disp_err_cm"] = 100 * float(np.linalg.norm((hand[j] - real_ro[j]) - (g.end[j] - real_ro[j])))
                    rec["readout_real_err_cm"] = 100 * float(np.linalg.norm(real_ro[j] - g.end[j]))
                _write(a.out, rec)
            if a.save_frames and gi < a.save_frames:
                np.savez_compressed(os.path.splitext(a.out)[0] + f"_g{gi}_s{sc}_w{w}.npz", imagined=frames,
                                    real=np.stack(g.frames), disp_real=g.disp_real)
        print(f"group {gi + 1}/{len(gs)} done", flush=True)
    summarize(a.out, "scale")


def _mover_exec(env, state, text, fp, target, grip: float, radius: float = 0.03, stride: int = 4, frames: int = 9,
                grip_after: float | None = None, final: bool = False):
    """Execute a move with the deployed controller (``trust`` steering, closed loop, ``Mover``) from a saved state,
    the gripper as it is (``grip``, LIBERO's sign: +1 closed), then set to ``grip_after`` (None: kept); returns the
    observations every ``stride`` steps (padded with the last to ``frames``) and the hand path (``final``: and the
    observation where the move ended)."""
    from vlmrl.flexpi.libero_sim import Mover, eef, restore
    obs = restore(env, state)
    mover = Mover(env, text, "trust", fp, radius=radius)
    mover.reset(grip=grip)
    seen = [obs]
    step = mover._step

    def recording(a):
        o = step(a)
        seen.append(o)
        return o

    mover._step = recording
    from vlmrl.flexpi.cond import lora_off
    with lora_off(fp.model):                          # the deployed policy: Flex-π as released (adapters are imagination's)
        mover.move(obs, target, grip_after)
    obs_list = seen[::stride][:frames]
    obs_list += [seen[-1]] * (frames - len(obs_list))
    path = np.stack([eef(o) for o in seen])
    return (obs_list, path, seen[-1]) if final else (obs_list, path)


def composite_point(fp, cam: dict, p: np.ndarray):
    """Where a world point appears in the agentview part of Flex-π's composite ([row, col] of the 448x512 composite):
    a blob drawn at its projection, composited as the cameras are; None if the camera does not see it."""
    from vlmrl.flexpi.command import project
    from vlmrl.flexpi.cond import gaussian, to_stored
    S = int(cam["size"])
    if (np.linalg.inv(cam["cam_to_world"]) @ np.r_[p, 1.0])[2] <= 0:
        return None
    blob = gaussian(S, to_stored(project(np.asarray(p, np.float64)[None], cam["K"], cam["cam_to_world"])[0], S), 3.0)
    img = (np.stack([blob, 0 * blob, 0 * blob], -1) * 255).astype(np.uint8)
    z = np.zeros((S, S), np.uint16)
    comp = fp.inputs_from_frames(img, np.zeros_like(img), np.zeros(8, np.float32), z, z)["image"][0, 0].float().cpu().numpy()
    region = comp[288:, :256]
    if region.max() <= -0.9:                          # off the image
        return None
    r, c = np.unravel_index(np.argmax(region), region.shape)
    return np.array([288 + r, c], np.float64)


def locate(template: np.ndarray, frame: np.ndarray, center: np.ndarray, radius: int = 56) -> np.ndarray:
    """Where ``template`` (grayscale) best matches ``frame`` (composite RGB uint8) near ``center`` [row, col] (normalized
    cross-correlation), as the template's centre [row, col]."""
    import cv2
    g = cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_RGB2GRAY)
    h = template.shape[0] // 2
    r0, c0 = (int(max(288, center[0] - radius - h)), int(max(0, center[1] - radius - h)))
    r1, c1 = (int(min(448, center[0] + radius + h + 1)), int(min(256, center[1] + radius + h + 1)))
    win = g[r0:r1, c0:c1]
    if win.shape[0] <= template.shape[0] or win.shape[1] <= template.shape[1]:
        return np.array(center, np.float64)
    res = cv2.matchTemplate(win, template, cv2.TM_CCOEFF_NORMED)
    r, c = np.unravel_index(np.argmax(res), res.shape)
    return np.array([r0 + r + h, c0 + c + h], np.float64)


def cmd_contact(a):
    """Contact moves in the simulator. Along a scripted pick-and-place of each task's first BDDL goal
    (``libero_sim.pick_place_moves``: above the object, down and close, lift, over the target, down and open, lift),
    from each state two moves: the scripted one (A) and the same turned 90-180 degrees about the vertical (B, same
    length and grip; a vertical move is pushed sideways instead). Both are executed by the deployed controller
    (``trust``, closed loop, Flex-π as released) from the same state and imagined by the command-conditioned model
    (``--cond``); the episode continues along A. Per move: the hand (readout) and the goal OBJECT (located by template
    matching in the composite's agentview, the same locator on real and imagined frames) imagined vs real, at the
    window's end (step 32) and where the move really ended, in cm; and sensitivity (closer to its own move's real
    outcome than to the other's). Moves where the object really moved over 2 cm are contact moves."""
    from robosuite.utils.transform_utils import quat2axisangle

    from vlmrl.flexpi.cond import command_features, load_cameras, make_cmd
    from vlmrl.flexpi.imagine import imagine
    from vlmrl.flexpi.libero_sim import eef, entity_pos, libero_task, pick_place_goals, pick_place_moves, settle, snapshot
    from vlmrl.flexpi.runtime import FlexPi
    from vlmrl.flexpi.steer import steps_for
    probe = _load_script("flexpi_imagine_probe")
    cams = load_cameras(a.cameras)
    fp = FlexPi(a.repo, a.ckpt, intrinsics=a.intrinsics, seed=a.seed, libero_root=a.libero_root)
    from vlmrl.flexpi import cond
    cond.load(fp.model, a.cond)
    readout = probe.Readout().cuda().eval()
    readout.load_state_dict(torch.load(a.readout, map_location="cuda"))
    ro = lambda fr: readout(torch.as_tensor(np.asarray(fr)).cuda()).detach().cpu().numpy().astype(np.float64)
    rng = np.random.default_rng(a.seed)
    H = fp.horizon
    for suite in a.suites:
        cam = cams[suite] if suite in cams else cams["_".join(suite.split("_")[:2])]
        for task_id in a.tasks:
            env, text, inits = libero_task(suite, task_id, a.seed)
            prompt = fp.prompt(text)
            for k in range(a.states):
                env.reset()
                obs = settle(env, env.set_init_state(inits[k % len(inits)]), 30)
                goals = pick_place_goals(env)
                if not goals:
                    continue
                obj = goals[0][0]
                grip = -1.0
                for i, (target, g) in enumerate(pick_place_moves(env)[:6]):
                    state, start = snapshot(env), eef(obs)
                    inp = fp.inputs_from_libero(obs, env)
                    dA = np.asarray(target, np.float64) - start
                    th = rng.uniform(np.pi / 2, np.pi) * rng.choice([-1, 1])
                    if np.linalg.norm(dA[:2]) > 0.02:
                        c_, s_ = np.cos(th), np.sin(th)
                        dB = np.array([c_ * dA[0] - s_ * dA[1], s_ * dA[0] + c_ * dA[1], dA[2]])
                    else:                                                       # vertical: push sideways instead
                        dB = dA + np.r_[0.06 * np.cos(th), 0.06 * np.sin(th), 0.0]
                    disp = np.stack([dA, dB])
                    st0 = np.r_[start, quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]
                    n_cmd = steps_for(np.linalg.norm(disp, axis=1), horizon=H)
                    anc = fp.anchors([inp], [prompt], samples=2)
                    fr0 = (np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]),
                           np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]))
                    anc["cmd"] = make_cmd(fp, command_features(fp, disp, n_cmd, np.array([g, g])), a.cond_mode, cams,
                                          [suite, suite], np.stack([st0, st0]), frames=[fr0, fr0])
                    t0 = time.time()
                    with torch.no_grad():
                        frames = fp.decode(imagine(fp, anc, steps=a.steps, cfg=a.cfg)["v"])
                    sec = time.time() - t0
                    obj0 = entity_pos(env, obj)
                    c0 = composite_point(fp, cam, obj0)
                    start_comp = composite(fp, inp)
                    import cv2
                    tmpl = None
                    if c0 is not None:
                        gs_ = cv2.cvtColor(start_comp, cv2.COLOR_RGB2GRAY)
                        r_, c_ = int(c0[0]), int(c0[1])
                        if 300 <= r_ < 436 and 12 <= c_ < 244:
                            tmpl = gs_[r_ - 10:r_ + 11, c_ - 10:c_ + 11]
                    px_cm = None
                    if c0 is not None:
                        dx, dy = composite_point(fp, cam, obj0 + [0.05, 0, 0]), composite_point(fp, cam, obj0 + [0, 0.05, 0])
                        if dx is not None and dy is not None:
                            px_cm = (np.linalg.norm(dx - c0) + np.linalg.norm(dy - c0)) / 10.0
                    real = {}
                    for j in (1, 0):                                            # B, then A (the episode continues)
                        obs_list, path, last = _mover_exec(env, state, text, fp, start + disp[j], grip, a.radius,
                                                           grip_after=g, final=True)
                        comps = [composite(fp, fp.inputs_from_libero(o, env)) for o in obs_list]
                        end_comp = composite(fp, fp.inputs_from_libero(last, env))
                        real[j] = {"frames": np.stack(comps), "end_comp": end_comp, "hand32": eef(obs_list[-1]),
                                   "hand_end": eef(last), "obj_end": entity_pos(env, obj), "steps": len(path) - 1}
                        if j == 0:
                            obs = last
                    grip = g
                    hand_im = ro(frames[:, -1])
                    loc = lambda fr: locate(tmpl, fr, c0) if tmpl is not None else None
                    obj_im = [loc(frames[j, -1]) for j in range(2)]
                    obj_re32 = [loc(real[j]["frames"][-1]) for j in range(2)]
                    obj_reE = [loc(real[j]["end_comp"]) for j in range(2)]
                    obj_true = [composite_point(fp, cam, real[j]["obj_end"]) for j in range(2)]
                    for j, name in enumerate("AB"):
                        o = 1 - j
                        rec = {"suite": suite, "task": task_id, "state": k, "move": name, "script": i,
                               "grip": float(g), "sec": sec / 2, "cmd_cm": 100 * float(np.linalg.norm(disp[j])),
                               "steps": real[j]["steps"],
                               "follow_err_cm": 100 * float(np.linalg.norm(real[j]["hand_end"] - (start + disp[j]))),
                               "hand_err32_cm": 100 * float(np.linalg.norm(hand_im[j] - real[j]["hand32"])),
                               "hand_err_end_cm": 100 * float(np.linalg.norm(hand_im[j] - real[j]["hand_end"])),
                               "hand_own_closer": float(np.linalg.norm(hand_im[j] - real[j]["hand_end"])
                                                        < np.linalg.norm(hand_im[j] - real[o]["hand_end"])),
                               "obj_moved_cm": 100 * float(np.linalg.norm(real[j]["obj_end"] - obj0)),
                               "obj_sep_cm": 100 * float(np.linalg.norm(real[j]["obj_end"] - real[o]["obj_end"])),
                               "psnr_agentview_own": float(np.mean([psnr(frames[j, t, 288:, :256], real[j]["frames"][t][288:, :256]) for t in range(1, 9)])),
                               "psnr_agentview_other": float(np.mean([psnr(frames[j, t, 288:, :256], real[o]["frames"][t][288:, :256]) for t in range(1, 9)]))}
                        if px_cm and obj_im[j] is not None:
                            rec["obj_err32_cm"] = float(np.linalg.norm(obj_im[j] - obj_re32[j]) / px_cm)
                            rec["obj_err_end_cm"] = float(np.linalg.norm(obj_im[j] - obj_reE[j]) / px_cm)
                            rec["obj_own_closer"] = float(np.linalg.norm(obj_im[j] - obj_reE[j]) <
                                                          np.linalg.norm(obj_im[j] - obj_reE[o]))
                            if obj_true[j] is not None:                         # the locator itself, on the real frame
                                rec["obj_locator_err_cm"] = float(np.linalg.norm(obj_reE[j] - obj_true[j]) / px_cm)
                        _write(a.out, rec)
                        print(json.dumps(rec), flush=True)
            env.close()
    rows = [json.loads(l) for l in open(a.out)]
    for name, sel in (("all", lambda r: True), ("contact", lambda r: r["obj_moved_cm"] > 2.0),
                      ("contact, objects apart", lambda r: r["obj_moved_cm"] > 2.0 and r["obj_sep_cm"] > 2.0)):
        rs = [r for r in rows if sel(r)]
        if not rs:
            continue
        med = lambda k: np.nanmedian([r[k] for r in rs if r.get(k) is not None]) if any(r.get(k) is not None for r in rs) else float("nan")
        mean = lambda k: np.nanmean([r[k] for r in rs if r.get(k) is not None]) if any(r.get(k) is not None for r in rs) else float("nan")
        print(f"{name}: n={len(rs)} hand err end {med('hand_err_end_cm'):.1f} cm (at 32 steps {med('hand_err32_cm'):.1f}), "
              f"hand own-closer {mean('hand_own_closer'):.2f}; object err end {med('obj_err_end_cm'):.1f} cm "
              f"(at 32 {med('obj_err32_cm'):.1f}; locator on real frames {med('obj_locator_err_cm'):.1f}), "
              f"object own-closer {mean('obj_own_closer'):.2f}; agentview PSNR own {mean('psnr_agentview_own'):.2f} "
              f"other {mean('psnr_agentview_other'):.2f}", flush=True)


def cmd_sim(a):
    """In the simulator: from LIBERO states (benchmark starts after 0-``--warm`` policy steps), two moves A and B
    (6-12 cm, at least ~120 degrees apart). Per method, each move's chunk is executed open loop (32 steps) from the
    same state: ``ita`` imagines the move's future (guided, ``--scale``) and acts on it; ``trust`` is the trust-steered
    chunk (imagined by Flex-π's free generation); ``trust_mover`` executes the move with the deployed controller
    (trust steering, closed loop) instead; ``cond_trust`` the same, imagined by the command-conditioned model
    (``--cond``, ``--cfg``); ``cond_ita`` acts on that conditioned imagination (open loop). Reports command following (the real end
    against the command), consistency (the imagined hand / frames against the same chunk's real outcome) and
    sensitivity (closer to its own move's real outcome than to the other's)."""
    from robosuite.utils.transform_utils import quat2axisangle

    from vlmrl.flexpi.cond import command_features, load_cameras, make_cmd
    from vlmrl.flexpi.imagine import act, imagine, imagine_then_act
    from vlmrl.flexpi.steer import steps_for
    cams = load_cameras(a.cameras) if a.cameras else None
    from vlmrl.flexpi.libero_sim import Mover, eef, libero_task, settle, snapshot
    from vlmrl.flexpi.runtime import FlexPi, split_views
    from vlmrl.flexpi.steer import Steer
    probe = _load_script("flexpi_imagine_probe")
    fp = FlexPi(a.repo, a.ckpt, intrinsics=a.intrinsics, seed=a.seed, libero_root=a.libero_root)
    if a.cond:
        from vlmrl.flexpi import cond
        cond.load(fp.model, a.cond)
    readout = probe.Readout().cuda().eval()
    readout.load_state_dict(torch.load(a.readout, map_location="cuda"))
    ro = lambda fr: readout(torch.as_tensor(np.asarray(fr)).cuda()).detach().cpu().numpy().astype(np.float64)
    rng = np.random.default_rng(a.seed)
    H = fp.horizon
    for suite in a.suites:
        for task_id in a.tasks:
            env, text, inits = libero_task(suite, task_id, a.seed)
            prompt = fp.prompt(text)
            for k in range(a.states):
                env.reset()
                obs = settle(env, env.set_init_state(inits[k % len(inits)]), 30)
                obs, _ = Mover(env, text, "policy", fp).policy_steps(obs, int(rng.integers(0, a.warm + 1)))
                state = snapshot(env)
                start = eef(obs)
                inp = fp.inputs_from_libero(obs, env)
                grip = 1.0 if obs["robot0_gripper_qpos"][0] < 0.035 else -1.0
                dA = rng.normal(size=3)
                dA = dA / np.linalg.norm(dA) * rng.uniform(0.06, 0.12)
                dB = rng.normal(size=3)
                dB -= max(0.0, dB @ dA / (dA @ dA) + 0.5) * dA
                dB = dB / np.linalg.norm(dB) * rng.uniform(0.06, 0.12)
                disp = np.stack([dA, dB])
                cmd = Steer(disp=disp, n=np.array([H, H]), grip=np.array([grip, grip]), method="trust", seg=None)
                for method in a.methods:
                    gen = torch.Generator().manual_seed(a.seed + 1000 * task_id + k)
                    fp.gen.manual_seed(a.seed + 1000 * task_id + k)
                    t0 = time.time()
                    anc = fp.anchors([inp], [prompt], samples=2)
                    if method.startswith("cond"):
                        n_cmd = steps_for(np.linalg.norm(disp, axis=1), horizon=H)      # the controller's pace
                        st0 = np.r_[start, quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]
                        fr0 = (np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]),
                               np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]))
                        anc["cmd"] = make_cmd(fp, command_features(fp, disp, n_cmd, np.array([grip, grip])),
                                              a.cond_mode, cams, [suite, suite], np.stack([st0, st0]), frames=[fr0, fr0])
                    chunks = None
                    if method == "ita":
                        out = imagine_then_act(fp, anc, cmd, steps=a.steps, guide_scale=a.scale, guide_iters=a.iters,
                                               act_steer=cmd if a.act_trust else None, gen=gen)
                        chunks, frames = out["action"], fp.decode(out["latents"]["v"])
                    elif method.startswith("cond"):
                        with torch.no_grad():
                            x = imagine(fp, anc, steps=a.steps, gen=gen, cfg=a.cfg)
                            if method == "cond_ita":
                                chunks = act(fp, anc, x, 0.0, steer=cmd if a.act_trust else None, gen=gen)
                        frames = fp.decode(x["v"])
                    else:
                        frames = fp.imagine([inp], [prompt], samples=2)["frames"]
                        if method == "trust":
                            from vlmrl.flexpi.cond import lora_off
                            with lora_off(fp.model):
                                chunks = fp.chunks([inp, inp], [prompt, prompt], cmd)
                    sec = time.time() - t0
                    real = []
                    for j in range(2):
                        if chunks is not None:                          # the chunk open loop
                            obs_list, path = probe._gt_chunk(env, state, chunks[j])
                        else:                                           # the deployed controller: trust, closed loop
                            obs_list, path = _mover_exec(env, state, text, fp, start + disp[j], grip, a.radius)
                        real.append({"frames": np.stack([composite(fp, fp.inputs_from_libero(o, env)) for o in obs_list]),
                                     "end": path[-1], "path": path})
                    ends = np.stack([r["end"] for r in real])
                    hand = ro(frames[:, -1])
                    real_ro = ro(np.stack([r["frames"][-1] for r in real]))
                    oc = own_closer(hand, ends)
                    for j, name in enumerate("AB"):
                        o = 1 - j
                        T = min(frames.shape[1], real[j]["frames"].shape[0])
                        ps = {f"psnr_{view}_{ref}": float(np.mean([psnr(split_views(frames[j, t])[view],
                                                                       split_views(real[r]["frames"][t])[view])
                                                                  for t in range(1, T)]))
                              for view in ("agentview", "wrist") for ref, r in (("own", j), ("other", o))}
                        rec = {"suite": suite, "task": task_id, "state": k, "method": method, "move": name,
                               "sec": sec / 2, "cmd_cm": 100 * float(np.linalg.norm(disp[j])),
                               "follow_err_cm": 100 * float(np.linalg.norm(ends[j] - (start + disp[j]))),
                               "real_disp_cos": float((ends[j] - start) @ disp[j] / (np.linalg.norm(ends[j] - start)
                                                                                      * np.linalg.norm(disp[j]) + 1e-9)),
                               "consist_hand_cm": 100 * float(np.linalg.norm(hand[j] - ends[j])),
                               "readout_real_cm": 100 * float(np.linalg.norm(real_ro[j] - ends[j])),
                               "hand_own_closer": oc[j],
                               "real_sep_cm": 100 * float(np.linalg.norm(ends[0] - ends[1])), **ps}
                        _write(a.out, rec)
                        print(json.dumps(rec), flush=True)
            env.close()
    summarize(a.out, "method")


def summarize(path, by: str):
    rows = [json.loads(l) for l in open(path)]
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float)) and k not in ("group", "task", "branch", by)]
    for v in sorted({r[by] for r in rows}):
        rs = [r for r in rows if r[by] == v]
        stats = []
        for k in keys:
            xs = [r[k] for r in rs if isinstance(r.get(k), (int, float)) and np.isfinite(r[k])]
            if xs:
                stats.append(f"{k} {np.median(xs) if k.endswith('_cm') else np.mean(xs):.3f}")
        print(f"{by}={v} n={len(rs)} " + " ".join(stats), flush=True)


def main():
    from vlmrl.flexpi.runtime import limit_memory
    limit_memory()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("idm", "steer"):
        s = sub.add_parser(name)
        s.add_argument("--repo", required=True)
        s.add_argument("--ckpt", required=True)
        s.add_argument("--intrinsics", required=True)
        s.add_argument("--adapter", default=None)
        s.add_argument("--data", required=True, help="a directory of flexpi_collect.py --branch files")
        s.add_argument("--groups", type=int, default=20)
        s.add_argument("--every", type=int, default=1)
        s.add_argument("--first", type=int, default=0)
        s.add_argument("--seed", type=int, default=0)
        s.add_argument("--out", required=True)
    sub.choices["idm"].add_argument("--levels", type=float, nargs="+", default=[0.0, 0.3, 0.6, 0.9, 1.0])
    q = sub.choices["steer"]
    q.add_argument("--scales", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2])
    q.add_argument("--iters", type=int, default=1)
    q.add_argument("--steps", type=int, default=8)
    q.add_argument("--until", type=float, default=0.0)
    q.add_argument("--readout", default=None)
    q.add_argument("--cond", default=None, help="a command-conditioned model (flexpi_cond_train.py): imagine each "
                                                 "branch's own hindsight command instead of guiding")
    q.add_argument("--cfgs", type=float, nargs="+", default=[1.0, 2.0], help="classifier-free guidance weights (--cond)")
    q.add_argument("--cond-mode", default="feat", choices=["feat", "maps", "both", "goal"])
    q.add_argument("--cameras", default=None, help="scripts/flexpi_cameras.py's JSON (--cond-mode maps / both)")
    q.add_argument("--save-frames", type=int, default=0, help="save the imagined and real frames of this many groups")
    m = sub.add_parser("sim")
    for k in ("--repo", "--ckpt", "--intrinsics", "--out", "--readout"):
        m.add_argument(k, required=True)
    m.add_argument("--libero-root", default=None, help="a LIBERO tree (e.g. LIBERO-PRO for its perturbed suites)")
    m.add_argument("--suites", nargs="+", default=["libero_spatial"])
    m.add_argument("--tasks", type=int, nargs="+", default=[0, 1])
    m.add_argument("--states", type=int, default=2)
    m.add_argument("--warm", type=int, default=60)
    m.add_argument("--methods", nargs="+", default=["ita", "trust"])
    m.add_argument("--scale", type=float, default=0.2)
    m.add_argument("--iters", type=int, default=1)
    m.add_argument("--steps", type=int, default=8)
    m.add_argument("--act-trust", action="store_true", help="also trust-project the acted chunk onto the command")
    m.add_argument("--cond", default=None, help="a command-conditioned model (flexpi_cond_train.py) for cond_* methods")
    m.add_argument("--cfg", type=float, default=1.0)
    m.add_argument("--cond-mode", default="feat", choices=["feat", "maps", "both", "goal"])
    m.add_argument("--cameras", default=None, help="scripts/flexpi_cameras.py's JSON (--cond-mode maps / both)")
    m.add_argument("--radius", type=float, default=0.03)
    m.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("contact")
    for k in ("--repo", "--ckpt", "--intrinsics", "--out", "--readout", "--cond", "--cameras"):
        c.add_argument(k, required=True)
    c.add_argument("--libero-root", default=None)
    c.add_argument("--suites", nargs="+", default=["libero_spatial"])
    c.add_argument("--tasks", type=int, nargs="+", default=[0, 1])
    c.add_argument("--states", type=int, default=2)
    c.add_argument("--cond-mode", default="both", choices=["feat", "maps", "both", "goal"])
    c.add_argument("--cfg", type=float, default=1.0)
    c.add_argument("--steps", type=int, default=8)
    c.add_argument("--radius", type=float, default=0.03)
    c.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("summarize")
    s.add_argument("path")
    s.add_argument("--by", default="level")
    a = p.parse_args()
    if a.cmd == "summarize":
        return summarize(a.path, a.by)
    {"idm": cmd_idm, "steer": cmd_steer, "sim": cmd_sim, "contact": cmd_contact}[a.cmd](a)


if __name__ == "__main__":
    main()
