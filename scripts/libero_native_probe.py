"""Go / no-go #2 for a native-chunk WAM (``vlmrl/wam/native_wam.py``): does it imagine its own steered execution?

Start states (``--set``) as ``libero_wam_probe.py``'s: ``train`` (held-out demonstrations' recorded states of training
tasks), ``heldout`` (held-out tasks' demonstrations; zero-shot), ``pro`` (LIBERO-PRO position swaps' benchmark starts,
a demonstration retargeted to them; zero-shot). From each, several commands (the waypoint expert's next move, turned
90° / 180°, half / one and a half its length, random, the other grip), each executed two ways:

* **real**: in the simulator, by the WAM policy steered toward the command (``--method``: ``wamtrust`` = its chunks
  projected onto a 3 cm ball around the remaining displacement, Flex-π's recipe; ``wam`` = its learned steering; a
  closed loop of chunks), then the waypoint expert finishing the task with the same executor (``--finish-moves`` at
  most; ``--finish straight``: the straight-line controller, a stronger finisher than a weak executor): the truth is
  **success, then fewer moves to success**; the second truth is the outcome's distance (hand + goal objects, cm) to
  where the expert's own move lands;
* **imagined**: the same loop with the world mode supplying the next observation (``imagine_moves``, ``--imagine``
  the same steering), from the same observation.

Where imagination's error comes from, per move: the world model's **one-step** error (each real chunk, from the real
observation before it), its **teacher-forced** error after 1, 2, ... real chunks fed in turn (compounding of the
world model alone), and the closed loop's end error by how many chunks the real move took (the re-sampled policy
on imagined observations on top).

Reported: real vs imagined end positions of the hand and the goal object; sensitivity (the imagined hand / object
closer to its own command's real outcome than to the other commands'); and how often rewards rank the commands of a
state like the truth: value-first (``pref_wam_value_reach``: success head, value head, the goal object's distance to
its target, the hand's to the object), the value head alone, object-then-reach on the imagined and on the real
outcome, and ``action_align`` (the command against the expert's).

    python scripts/libero_native_probe.py --wam runs/libero_native/wam/wam.pt --libero-root <LIBERO-PRO> \\
        --hdf5-dir <hdf5> --set heldout --tasks libero_spatial:7-9 libero_object:7-9 --states 6 --out probe.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from libero_wam_probe import MOVES, action_align, perturb, prefer_keys  # noqa: E402

REWARDS = {"wam/value_reach": (1.0, 0.005, 1.0, 1.0), "wam/value": (0.0,), "wam/obj_reach": (1.0, 1.0, 1.0),
           "wamnf/value_reach": (1.0, 0.005, 1.0, 1.0), "wamnf/value": (0.0,),   # imagination before the grip fix
           "real/value_reach": (1.0, 0.005, 1.0, 1.0), "real/value": (0.0,), "real/obj_reach": (1.0, 1.0, 1.0),
           "action_align": (0.0,)}               # real/*: the scorers on the real outcome (their ceiling)
TRUTHS = {"success_then_moves": (("truth_success", "truth_neg_moves"), (0.5, 1.0)),
          "reference_distance": (("truth_neg_ref_dist",), (2.0,))}


def keys(success, value, hand, obj, target) -> dict:
    """Reward keys of one outcome (cm, world): value-first, value, object-then-reach."""
    d_obj = -float(np.linalg.norm(np.asarray(target) - obj)) if np.isfinite(target).all() and np.isfinite(obj).all() \
        else float("nan")
    d_hand = -float(np.linalg.norm(np.asarray(obj) - hand)) if np.isfinite(obj).all() else float("nan")
    return {"value_reach": (float(success), float(value), d_obj, d_hand), "value": (float(value),),
            "obj_reach": (float(success), d_obj, d_hand)}


def _state(w, inp, prev, text):
    """A ``NativeWAM`` episode state at a real observation ``inp`` (``libero_inputs``), its history the previous
    chunk's (``prev`` = (inputs, executed chunk) or None), as the runtime builds it."""
    import torch
    st = w.init([inp], [text])[0]
    if prev is not None:
        zp = w.encode([prev[0]["frames"]])[0]
        st["z"] = torch.cat([zp[None].repeat(w.cfg.history - 1, *[1] * zp.dim()), st["z"][-1:]])
        st["past"] = _pad(prev[1], w.H)
    return st


def _pad(chunk, H):
    """An executed chunk (shorter at a move's end) padded to H with still actions, the gripper as last commanded."""
    c = np.asarray(chunk, np.float32)
    if len(c) >= H:
        return c[:H]
    pad = np.zeros((H - len(c), 7), np.float32)
    pad[:, 6] = c[-1, 6] if len(c) else -1.0
    return np.concatenate([c, pad])


def chunk_errors(w, rec, final, text):
    """For one real move (``Mover.record``: per chunk (inputs before, executed actions, hand after); ``final`` the
    inputs after the move): the world model's one-step hand / object errors (cm) per chunk, its teacher-forced
    errors after each chunk (the real chunks fed in turn to its own predictions), the success probability and
    value its heads give the real outcome (the last chunk's one step from the real observation before it), and the
    teacher-forced end state (14-D: the outcome imagined given the executed chunks)."""
    if not rec:
        return [], [], [], [], float("nan"), float("nan"), None
    inps = [r[0] for r in rec] + [final]
    chunks = [_pad(r[1], w.H) for r in rec]
    one = [_state(w, inps[k], (inps[k - 1], rec[k - 1][1]) if k else None, text) for k in range(len(rec))]
    nxt, _ = w.world(one, np.stack(chunks))
    real = np.stack([i["state"] for i in inps[1:]])
    e1h = [float(np.linalg.norm(n["state"][0:3] - r[0:3])) for n, r in zip(nxt, real)]
    e1o = [float(np.linalg.norm(n["state"][8:11] - r[8:11])) for n, r in zip(nxt, real)]
    st, eth, eto = one[0], [], []
    for k, c in enumerate(chunks):
        st = w.world([st], c[None])[0][0]
        eth.append(float(np.linalg.norm(st["state"][0:3] - real[k][0:3])))
        eto.append(float(np.linalg.norm(st["state"][8:11] - real[k][8:11])))
    return e1h, e1o, eth, eto, float(nxt[-1]["success"]), float(nxt[-1]["value"]), st["state"].tolist()


def record_blocks(mover, env, obs, inputs, H: int) -> list:
    """A non-WAM executor's move as the WAM's chunks (``Mover.record``'s format): ``mover``'s steps grouped into blocks
    of ``H`` actions, each with the WAM inputs (``inputs(obs)``) of the observation before it. Returns the list, filled
    as the move runs."""
    rec, last, base = [], {"obs": obs, "acts": []}, mover._step

    def step(a):
        if len(last["acts"]) % H == 0:                 # a block starts here: the observation before it
            rec.append((inputs(last["obs"]), [], None))
        ob = base(a)
        rec[-1][1].append(np.asarray(a, np.float32))
        last["acts"].append(a)
        last["obs"] = ob
        return ob
    mover._step = step
    return rec


def run_task(job):
    """One task's rows (a worker: its own LIBERO env and WAM)."""
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["MUJOCO_EGL_DEVICE_ID"] = str(job["gpu"])
    import h5py

    from libero_wam_collect import Expert

    from vlmrl.flexpi.libero_sim import (Mover, eef, entity_pos, goal_entities, goal_positions, libero_task, restore,
                                         retarget, settle, snapshot, waypoints)
    from vlmrl.flexpi.runtime import add_paths
    from vlmrl.flexpi.server import VLM_TO_WORLD, budget
    a = job["args"]
    add_paths(a["repo"], a["libero_root"])
    from vlmrl.wam.native_wam import NativeWAMRuntime, imagine_moves, libero_inputs
    suite, tid = job["suite"], job["task_id"]
    rng = np.random.default_rng(job["seed"])
    rt = NativeWAMRuntime(a["wam"], policy_steps=a["policy_steps"], seed=job["seed"], trust_base=a["trust_base"],
                          q=a["q"], q_guidance=a["q_guidance"], fixed_noise=a["fixed_noise"])
    w = rt.wam
    w.sample_steps = a["sample_steps"]
    executor = rt
    if not a["method"].startswith("wam"):              # Flex-π executes the real moves; the WAM imagines them
        from vlmrl.flexpi.runtime import FlexPi
        executor = FlexPi(a["repo"], a["ckpt"], intrinsics=a["intrinsics"], steps=a["fp_steps"], seed=job["seed"],
                          libero_root=a["libero_root"])
    env, text, inits = libero_task(suite, tid, job["seed"], hard_reset=False)
    names = goal_entities(env)
    base = "_".join(suite.split("_")[:2])
    from libero.libero import benchmark
    name = benchmark.get_benchmark_dict()[base]().get_task(tid).name
    with h5py.File(os.path.join(a["hdf5_dir"], base, f"{name}_demo.hdf5")) as f:
        ks = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))
        lo, _, hi = a["demos"].partition("-")
        ks = ks[int(lo):int(hi) + 1] if a["set"] == "train" else ks
        demos = [(f["data"][k]["states"][:], f["data"][k]["obs/ee_pos"][:], f["data"][k]["actions"][:, 6]) for k in ks]
    ent = lambda: np.array([(np.asarray(entity_pos(env, n)) * 100.0) if n else np.full(3, np.nan) for n in names])
    rows = []
    for si in range(a["states"]):
        states, ee, g = demos[int(rng.integers(len(demos)))]
        env.reset()
        if a["set"] == "pro":
            o0 = settle(env, env.set_init_state(inits[int(rng.integers(len(inits)))]), 30)
            here, st = goal_positions(env), env.get_sim_state()
            env.set_init_state(states[0])
            there = goal_positions(env)
            o0 = env.set_init_state(st)
            wps, grip0 = retarget(waypoints(ee, g), there, here), -1.0
        else:
            t = int(rng.integers(5, max(6, len(states) - 20)))
            o0 = restore(env, states[t], grip=float(g[t - 1]))
            wps = [(p, q) for p, q, i in waypoints(ee, g, index=True) if i > t]
            grip0 = 1.0 if g[t - 1] > 0 else -1.0
        snap = snapshot(env)
        inp0 = libero_inputs(o0, env, names, w.size)
        ref = Expert(wps).move(eef(o0), grip0)                          # VLM frame cm, grip (VLM: < 0 close)
        moves = {k: perturb(ref, k, rng, a["max_delta"]) for k in MOVES}
        to_world = lambda m, p: (p + VLM_TO_WORLD @ m[:3] / 100.0)
        libero_grip = lambda m: 0.0 if abs(m[3]) < 1e-6 else (1.0 if m[3] < 0 else -1.0)
        real = {}
        for kind, mv in moves.items():
            o = restore(env, snap)
            mover = Mover(env, text, a["method"], executor, max_steps=a["max_steps"])
            mover.grip = grip0
            ex = Expert(wps)
            ex.move(eef(o), grip0)
            mover.record = []
            fp_rec = None if mover.wam else record_blocks(mover, env, o, lambda ob: libero_inputs(ob, env, names, w.size),
                                                          w.H)
            r = mover.move(o, to_world(mv, eef(o)), libero_grip(mv) or None)
            rec, mover.record = (mover.record if fp_rec is None else fp_rec), None
            if rec and a["start_grip"]:                    # the start's gripper in the first chunk's context
                rec[0] = ({**rec[0][0], "grip": grip0}, *rec[0][1:])
            final_inp = libero_inputs(r.obs, env, names, w.size)
            hand1, objs1, done = eef(r.obs) * 100.0, ent(), bool(mover.success)
            errs = chunk_errors(w, rec, final_inp, text)
            o, steps, n_moves = r.obs, r.steps, 1
            fin = mover if a["finish"] == "wam" else Mover(env, text, "straight", max_steps=a["max_steps"])
            fin.grip = mover.grip
            while not done and n_moves < a["finish_moves"] + 1 and steps < budget(suite):
                e = ex.move(eef(o), fin.grip)
                rr = fin.move(o, to_world(np.r_[np.clip(e[:3], -a["max_delta"], a["max_delta"]), e[3]], eef(o)),
                              libero_grip(e) or None)
                o, steps, n_moves = rr.obs, steps + rr.steps, n_moves + 1
                done = bool(mover.success or fin.success)
            real[kind] = {"success": done, "moves": n_moves if done else np.inf, "hand": hand1, "objs": objs1,
                          "move_success": bool(r.success), "chunks": len(rec), "errs": errs, "rec": rec,
                          "final": final_inp}
        g0 = {"grip": grip0} if a["start_grip"] else {}
        st0 = w.init([{**inp0, **g0}] * len(moves), [text] * len(moves))
        tg = np.stack([to_world(m, eef(o0)) * 100.0 for m in moves.values()])
        proj = None if a["imagine"] == "none" else a["imagine"]
        trace = []
        end, info = imagine_moves(w, st0, tg, [libero_grip(m) for m in moves.values()],
                                  a["trust_base"] if proj else "3d", a["tol_cm"], a["max_chunks"], project=proj,
                                  track=a["track"], trace=trace)
        alt = None
        if a["save"] and a["start_grip"]:                  # imagination as before the start-grip fix, for comparison
            st_nf, trace_nf = w.init([inp0] * len(moves), [text] * len(moves)), []
            end_nf, info_nf = imagine_moves(w, st_nf, tg, [libero_grip(m) for m in moves.values()],
                                            a["trust_base"] if proj else "3d", a["tol_cm"], a["max_chunks"],
                                            project=proj, track=a["track"], trace=trace_nf)
            alt = (st_nf, trace_nf, end_nf, info_nf)
        objs0 = ent()
        ref_out = real["expert"]                           # the second truth: distance to the expert move's outcome
        for j, kind in enumerate(moves):
            rr, e = real[kind], end[j]["state"]
            ih, io, it = e[0:3], e[8:11], e[11:14]
            others = [k for k in moves if k != kind]
            rk = keys(rr["move_success"], np.nan, rr["hand"], rr["objs"][0], rr["objs"][1])
            rv = keys(rr["errs"][4] >= 0.5, rr["errs"][5], rr["hand"], rr["objs"][0], rr["objs"][1])
            ik = keys(info["success_prob"][j] >= 0.5, info["value"][j], ih, io, it if np.isfinite(rr["objs"][1]).all()
                      else np.full(3, np.nan))
            rows.append({
                "state": f"{suite}:{tid}#{si}", "task": f"{suite}:{tid}", "move": kind,
                "truth_success": float(rr["success"]), "truth_neg_moves": -float(rr["moves"]),
                "truth_neg_ref_dist": -float(np.linalg.norm(rr["hand"] - ref_out["hand"])
                                             + np.nansum(np.linalg.norm(rr["objs"] - ref_out["objs"], axis=-1))),
                "hand_err": float(np.linalg.norm(ih - rr["hand"])),
                "hand_err_other": float(np.mean([np.linalg.norm(ih - real[k]["hand"]) for k in others])),
                "obj_err": float(np.linalg.norm(io - rr["objs"][0])),
                "obj_err_other": float(np.mean([np.linalg.norm(io - real[k]["objs"][0]) for k in others])),
                "obj_moved_real": float(np.linalg.norm(rr["objs"][0] - objs0[0])),
                "hand_moved_real": float(np.linalg.norm(rr["hand"] - eef(o0) * 100.0)),
                "chunks": int(info["chunks"][j]), "reached_imagined": bool(info["reached"][j]),
                "wam/value_reach": ik["value_reach"], "wam/value": ik["value"], "wam/obj_reach": ik["obj_reach"],
                "real/obj_reach": rk["obj_reach"], "real/value_reach": rv["value_reach"], "real/value": rv["value"],
                "action_align": action_align(moves[kind], ref),
                "real_hand": rr["hand"].tolist(), "imag_hand": ih.tolist(), "real_obj": rr["objs"][0].tolist(),
                "imag_obj": io.tolist(), "value": float(info["value"][j]), "success_prob": float(info["success_prob"][j]),
                "real_chunks": rr["chunks"], "onestep_hand": rr["errs"][0], "onestep_obj": rr["errs"][1],
                "tf_hand": rr["errs"][2], "tf_obj": rr["errs"][3],
                "tf_imag_obj": rr["errs"][6][8:11] if rr["errs"][6] is not None else [np.nan] * 3})
            if a["save"]:
                rows[-1]["save"] = save_row(a["save"], f"{suite}_{tid}_{si}_{kind}.npz", w, text, st0[j], j, rr,
                                            trace, alt)
                if alt is not None:
                    e2 = alt[2][j]["state"]
                    ik2 = keys(alt[3]["success_prob"][j] >= 0.5, alt[3]["value"][j], e2[0:3], e2[8:11],
                               e2[11:14] if np.isfinite(rr["objs"][1]).all() else np.full(3, np.nan))
                    rows[-1]["wamnf/value_reach"], rows[-1]["wamnf/value"] = ik2["value_reach"], ik2["value"]
                    rows[-1]["wamnf/obj_reach"] = ik2["obj_reach"]
    env.close()
    return rows


def _seq(start, trace, j):
    """State j's imagined transitions from ``imagine_moves``' trace: [(state before, chunk, state after)]."""
    cur, out = start, []
    for live, chunks, after in trace:
        if j in live:
            k = live.index(j)
            out.append((cur, chunks[k], after[k]))
            cur = after[k]
    return out


def _pack(prefix, seq) -> dict:
    """Arrays of a list of (state before, chunk, state after) NativeWAM transitions (f16 latents)."""
    if not seq:
        return {}
    st = lambda xs, k: np.stack([np.asarray(x[k].cpu().numpy() if hasattr(x[k], "cpu") else x[k]) for x in xs])
    pre, nxt = [x[0] for x in seq], [x[2] for x in seq]
    return {f"{prefix}_pre_z": st(pre, "z").astype(np.float16), f"{prefix}_pre_past": st(pre, "past"),
            f"{prefix}_pre_state": st(pre, "state"), f"{prefix}_next_z": st(nxt, "z").astype(np.float16),
            f"{prefix}_next_past": st(nxt, "past"), f"{prefix}_next_state": st(nxt, "state"),
            f"{prefix}_chunks": np.stack([np.asarray(x[1], np.float32) for x in seq])}


def save_row(out_dir, name, w, text, start, j, rr, trace, alt) -> str:
    """One probe row's WAM states for offline scoring (``scripts/wam_value_experts.py eval``): the start, the real
    move's chunks (each as the state before, the executed chunk padded to H, the state after) and the imagined move's
    (``imag``; ``imagnf``: imagination before the start-grip fix)."""
    os.makedirs(out_dir, exist_ok=True)
    rec, final = rr["rec"], rr["final"]
    inps = [x[0] for x in rec] + [final]
    real = []
    for k in range(len(rec)):
        pre = _state(w, inps[k], (inps[k - 1], rec[k - 1][1]) if k else None, text)
        nxt = _state(w, inps[k + 1], (inps[k], rec[k][1]), text)
        real.append((pre, _pad(rec[k][1], w.H), nxt))
    d = {"text": w.text(text), **_pack("start", [(start, np.zeros((w.H, 7), np.float32), start)])}
    d = {k: v for k, v in d.items() if not k.startswith("start_next") and k != "start_chunks"}
    d = {k.replace("start_pre", "start"): v for k, v in d.items()}
    d.update(_pack("real", real))
    d.update(_pack("imag", _seq(start, trace, j)))
    if alt is not None:
        d.update(_pack("imagnf", _seq(alt[0][j], alt[1], j)))
    np.savez(os.path.join(out_dir, name), **d)
    return name


def pair_closer(rows: list[dict], key: str = "imag_obj", gaps=(0.0, 5.0, 10.0)) -> dict:
    """Discrimination where it is measurable: over pairs of commands from the same state whose first moved the goal
    object (> 1 cm) and whose real outcomes are more than ``gap`` cm apart, how often the first's imagined object is
    closer to its own real outcome than to the other's."""
    by: dict = {}
    for r in rows:
        by.setdefault(r["state"], []).append(r)
    out = {}
    for gap in gaps:
        hits = []
        for rs in by.values():
            for x in rs:
                if x["obj_moved_real"] <= 1.0:
                    continue
                for y in rs:
                    if y is x or np.linalg.norm(np.subtract(x["real_obj"], y["real_obj"])) <= gap:
                        continue
                    if not np.isfinite(x.get(key, [np.nan])).all():
                        continue
                    hits.append(np.linalg.norm(np.subtract(x[key], x["real_obj"]))
                                < np.linalg.norm(np.subtract(x[key], y["real_obj"])))
        out[f"gt{gap:g}cm"] = {"closer_to_own": round(float(np.mean(hits)), 3) if hits else None, "pairs": len(hits)}
    return out


def summarize(rows: list[dict]) -> dict:
    m = lambda k, rs=rows: float(np.mean([r[k] for r in rs])) if rs else float("nan")
    out = {"hand_err_cm": m("hand_err"), "hand_err_other_cm": m("hand_err_other"),
           "hand_closer_to_own": float(np.mean([r["hand_err"] < r["hand_err_other"] for r in rows])),
           "real_hand_moved_cm": m("hand_moved_real"), "imagined_chunks": m("chunks")}
    moved = [r for r in rows if r["obj_moved_real"] > 1.0]
    out["moved_object"] = {"moves": len(moved), "obj_err_cm": m("obj_err", moved), "obj_err_other_cm": m("obj_err_other", moved),
                           "obj_closer_to_own": float(np.mean([r["obj_err"] < r["obj_err_other"] for r in moved])) if moved
                           else float("nan")}
    out["still_object_err_cm"] = m("obj_err", [r for r in rows if r["obj_moved_real"] <= 1.0])
    out["moved_object_pairs"] = pair_closer(rows)
    tf = [r for r in moved if "tf_imag_obj" in r and np.isfinite(r["tf_imag_obj"]).all()]
    if tf:                                              # imagined given the executed chunks (the world model alone)
        by_state: dict = {}
        for r in rows:
            by_state.setdefault(r["state"], []).append(r)
        own = [np.linalg.norm(np.subtract(r["tf_imag_obj"], r["real_obj"])) for r in tf]
        other = [np.mean([np.linalg.norm(np.subtract(r["tf_imag_obj"], x["real_obj"])) for x in by_state[r["state"]]
                          if x is not r]) for r in tf]
        out["moved_object_given_chunks"] = {"moves": len(tf), "obj_err_cm": float(np.mean(own)),
                                            "obj_closer_to_own": float(np.mean(np.less(own, other))),
                                            "pairs": pair_closer(rows, "tf_imag_obj")}
    if rows and "onestep_hand" in rows[0]:              # where the closed loop's error comes from
        flat = lambda k: [x for r in rows for x in r[k]]
        out["onestep_hand_err_cm"] = float(np.mean(flat("onestep_hand"))) if flat("onestep_hand") else float("nan")
        out["onestep_obj_err_cm"] = float(np.mean(flat("onestep_obj"))) if flat("onestep_obj") else float("nan")
        out["teacher_forced_hand_err_cm_by_chunk"] = {
            str(k + 1): round(float(np.mean([r["tf_hand"][k] for r in rows if len(r["tf_hand"]) > k])), 2)
            for k in range(max(len(r["tf_hand"]) for r in rows))}
        out["teacher_forced_obj_err_cm_by_chunk"] = {
            str(k + 1): round(float(np.mean([r["tf_obj"][k] for r in rows if len(r["tf_obj"]) > k])), 2)
            for k in range(max(len(r["tf_obj"]) for r in rows))}
        out["closed_loop_err_cm_by_real_chunks"] = {
            str(c): {"moves": len(rs), "hand": round(m("hand_err", rs), 2), "obj": round(m("obj_err", rs), 2)}
            for c in sorted({r["real_chunks"] for r in rows}) for rs in [[r for r in rows if r["real_chunks"] == c]]}
    by: dict = {}
    for r in rows:
        by.setdefault(r["state"], {})[r["move"]] = r
    for tname, (tkeys, tm) in TRUTHS.items():
        if rows and tkeys[0] not in rows[0]:
            continue
        tk = lambda r: tuple(r[k] for k in tkeys)
        res = {}
        for rname, rm in REWARDS.items():
            if rows and rname not in rows[0]:           # rows of an older probe
                continue
            hits = []
            for mv in by.values():
                ks = list(mv)
                for i, x in enumerate(ks):
                    for y in ks[i + 1:]:
                        t = prefer_keys(tk(mv[x]), tk(mv[y]), tm)
                        if t == 0.5:
                            continue
                        kx = mv[x][rname] if isinstance(mv[x][rname], (list, tuple)) else (mv[x][rname],)
                        ky = mv[y][rname] if isinstance(mv[y][rname], (list, tuple)) else (mv[y][rname],)
                        w = prefer_keys(kx, ky, rm)
                        hits.append(1.0 if w == t else 0.5 if w == 0.5 else 0.0)
            res[rname] = {"accuracy": round(float(np.mean(hits)), 3) if hits else None, "pairs": len(hits)}
        out[f"rank_vs_{tname}"] = res
    out["truth_success_after_finish"] = m("truth_success")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wam", required=True)
    p.add_argument("--repo", default=os.path.expanduser("~/projects/flexpi_dev/flex-pi"))
    p.add_argument("--libero-root", required=True)
    p.add_argument("--hdf5-dir", required=True)
    p.add_argument("--set", choices=["train", "heldout", "pro"], required=True)
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--states", type=int, default=6)
    p.add_argument("--demos", default="45-49")
    p.add_argument("--finish", choices=["wam", "straight"], default="straight",
                   help="the finishing expert's executor: the probed one (wam) or the straight line")
    p.add_argument("--method", default="wamtrust", help="the real executor: wamtrust | wamproject | wam (the WAM), "
                   "trust | project (Flex-π: --ckpt, --intrinsics)")
    p.add_argument("--ckpt", default=None, help="Flex-π's checkpoint (a Flex-π executor)")
    p.add_argument("--intrinsics", default=None, help="Flex-π: a suite's meta/camera_intrinsics.json")
    p.add_argument("--fp-steps", type=int, default=4, help="Flex-π's denoising steps")
    p.add_argument("--imagine", default="trust", help="imagination's steering: trust | project | none (learned)")
    p.add_argument("--trust-base", default="none", help="the policy projected by trust / project: none | 3d")
    p.add_argument("--q", type=float, default=None, help="the advantage quantile asked for (adv_input WAMs)")
    p.add_argument("--q-guidance", type=float, default=1.0)
    p.add_argument("--fixed-noise", action="store_true",
                   help="the WAM policy from the same noise every chunk (the real and the imagined executor alike)")
    p.add_argument("--finish-moves", type=int, default=15)
    p.add_argument("--max-delta", type=float, default=15.0)
    p.add_argument("--max-steps", type=int, default=64, help="simulator steps per move")
    p.add_argument("--max-chunks", type=int, default=4, help="imagined chunks per move")
    p.add_argument("--track", choices=["world", "plan"], default="world",
                   help="imagination's hand for the loop's commands and stop: the imagined one, or the plan's")
    p.add_argument("--tol-cm", type=float, default=1.0)
    p.add_argument("--sample-steps", type=int, default=10)
    p.add_argument("--policy-steps", type=int, default=10)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--gpus", default="0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save", default="", help="a dir: every row's WAM states (start, real and imagined chunks) for "
                   "offline scoring (scripts/wam_value_experts.py eval)")
    p.add_argument("--no-start-grip", dest="start_grip", action="store_false",
                   help="imagination and the first real chunk's context with the gripper open at the start, as "
                   "before the start-grip fix")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from vlmrl.envs.libero import parse_tasks
    gpus = [int(g) for g in a.gpus.split(",")]
    jobs = [{"suite": s, "task_id": t, "seed": a.seed * 1009 + i, "gpu": gpus[i % len(gpus)], "args": vars(a)}
            for i, (s, t) in enumerate(parse_tasks(a.tasks))]
    t0, rows = time.time(), []
    with mp.get_context("spawn").Pool(min(a.workers, len(jobs))) as pool:
        for r in pool.imap_unordered(run_task, jobs):
            rows += r
            print(f"{r[0]['task'] if r else '?'}: {len(rows)} moves, {time.time() - t0:.0f}s", flush=True)
    res = summarize(rows)
    res.update(set=a.set, tasks=a.tasks, wam=a.wam, states=len({r["state"] for r in rows}), moves=len(rows))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    clean = [{k: v for k, v in r.items()} for r in rows]
    json.dump(clean, open(a.out.replace(".json", "_rows.json"), "w"), default=lambda x: x.tolist()
              if hasattr(x, "tolist") else str(x))
    if a.save:
        json.dump(clean, open(os.path.join(a.save, "rows.json"), "w"), default=lambda x: x.tolist()
                  if hasattr(x, "tolist") else str(x))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
