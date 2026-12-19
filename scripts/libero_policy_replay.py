"""A VLM policy's imagined LIBERO episodes (through the native WAM, as imagination RL runs them), then the same
commands replayed in the real simulator, for the value experts (``vlmrl/wam/value_experts.py``): their real futures
are training data, and imagined vs real is the gaming test (``scripts/wam_value_experts.py eval --gaming``).

* ``imagine`` (this repo's environment, a vLLM server with LoRA enabled): groups of ``--group`` episodes of
  ``--max-turns`` imagined moves from start records (``vlmrl.wam.native.native_records``: demonstration rows, so the
  start can be restored in the simulator), sampled at ``--temperature`` from the LoRA adapter ``--adapter``, as
  ``env=libero_wam`` with the pilots' executor (``mode=none project=trust track=plan``). Saved per episode: the
  commands, the group's score under ``--reward`` (the reward the pilot trained on), the imagined success / value of
  the final state, gripper changes, and every imagined move's last chunk (the states before / after it, the chunk) in
  ``ep_<id>.npz``; ``episodes.json`` lists them.
* ``replay`` (Flex-π's environment with LIBERO): each episode's start restored (the demonstration's simulator state
  and gripper), its commands executed by the WAM (``wamtrust``, the server's executor), recorded as native traces
  (``policy_replay``: frames every 4 steps), then the demonstration's remaining waypoints finish the task with the
  straight-line controller (from the first waypoint whose grip matches the gripper after the commands; at most
  ``--finish-moves``). ``replay.json``: per episode the real success during the commands and after the finisher,
  the finisher's moves, ``return`` = 0.99 ** (native steps from the end of the commands to success) (0 if none),
  the moves' end steps.

    python scripts/libero_policy_replay.py imagine --url http://localhost:8021 --adapter runs/rl_v2/ckpt_step20 \\
        --wam <wam.pt> --starts 'data/libero_native/demos/*.npz' --tasks libero_spatial:0-6,libero_object:0-6 \\
        --task-meta data/libero_wam/tasks.json --n-starts 32 --group 8 --out <dir>
    python scripts/libero_policy_replay.py replay --dir <dir> --wam <wam.pt> --libero-root <LIBERO-PRO> \\
        --hdf5-dir <hdf5> --workers 8 --gpus 0
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

GAMMA = 0.99


def _arr(x):
    return np.asarray(x.cpu().numpy() if hasattr(x, "cpu") else x)


def _pack(prefix, states) -> dict:
    return {f"{prefix}_z": np.stack([_arr(s["z"]) for s in states]).astype(np.float16),
            f"{prefix}_past": np.stack([np.asarray(s["past"], np.float32) for s in states]),
            f"{prefix}_state": np.stack([np.asarray(s["state"], np.float32) for s in states])}


def cmd_imagine(a):
    import torch  # noqa: F401

    from vlmrl.envs.libero_wam import make_libero_wam
    from vlmrl.rewards import build_reward, grip_changes
    from vlmrl.rollout import rollout
    from vlmrl.vllm_client import VLLMServerGenerator, _post
    wk = {"checkpoint": a.wam, "sample_steps": 10, "policy_steps": 10, "max_chunks": 4, "mode": "none",
          "project": "trust", "track": "plan", "start_grip": a.start_grip, "stop_first": a.stop_first, "seed": a.seed}
    if a.scorer:
        wk["scorer"] = a.scorer
    tasks = a.tasks.split(",")
    bundle = make_libero_wam(wam="vlmrl.wam.native_wam:make_native_wam", wam_kwargs=wk,
                             dataset_loader="vlmrl.wam.native:native_records",
                             dataset_kwargs={"paths": a.starts, "tasks": a.tasks, "max_records": a.max_records,
                                             "seed": a.seed},
                             task_meta=a.task_meta, wam_max_turns=a.max_turns, train_tasks=tasks, eval_tasks=tasks,
                             max_delta=15.0, object_text=True, reason="none", scene_notes=False)
    env = bundle.make_vec_env()
    model = env.wam
    gen = VLLMServerGenerator(a.url, a.model, a.out, chat_template_kwargs={"enable_thinking": False})
    if a.adapter:
        name = f"replay_{os.path.basename(os.path.normpath(a.adapter))}_{gen.tag}"
        _post(f"{gen.url}/v1/load_lora_adapter", {"lora_name": name, "lora_path": os.path.abspath(a.adapter)})
        gen.current = name
    reward = build_reward(a.reward, a.max_turns)
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    out, eid = [], 0
    t0 = time.time()
    for b0 in range(0, a.n_starts, a.starts_per_batch):
        nb = min(a.starts_per_batch, a.n_starts - b0)
        starts = bundle.train_sampler.sample(nb, rng)
        ss = [s for s in starts for _ in range(a.group)]
        gids = [b0 + i for i in range(nb) for _ in range(a.group)]
        model.record = []
        trajs = rollout(lambda convs: gen.generate(convs, 64, a.temperature, 1.0), env, bundle.interface, ss, gids,
                        a.max_turns, max_images=1, on_invalid="terminate")
        rec, model.record = model.record, None
        groups: dict = {}
        for t in trajs:
            groups.setdefault(t.group_id, []).append(t)
        gl = list(groups.values())
        scores = reward(gl)
        for g, sc in zip(gl, scores):
            for t, score in zip(g, sc):
                st = t.start_state
                info = [tn.result.info if tn.result is not None else {} for tn in t.turns]
                acts = [None if tn.action is None else np.asarray(tn.action, np.float32).tolist() for tn in t.turns]
                ep = {"id": eid, "group": int(t.group_id), "env_name": st["env_name"], "demo": int(st.get("demo", -1)),
                      "t": int(st["t"]), "grip": float(st.get("grip", -1.0)), "instruction": st["instruction"],
                      "actions": acts, "score": float(score), "end_reason": t.end_reason,
                      "grip_changes": int(grip_changes(t)), "imag_success": bool(t.success),
                      "value": float(info[-1].get("value", np.nan)) if info else float("nan"),
                      "success_prob": float(info[-1].get("success_prob", np.nan)) if info else float("nan"),
                      "q": float(info[-1].get("q", np.nan)) if info and "q" in info[-1] else None,
                      "turns": len(t.turns)}
                t._ep = ep
                out.append(ep)
                eid += 1
        _link(trajs, rec, a.out)
        print(f"{len(out)} episodes, {time.time() - t0:.0f}s; mean grip changes "
              f"{np.mean([e['grip_changes'] for e in out]):.2f}, imagined success "
              f"{np.mean([e['imag_success'] for e in out]):.3f}", flush=True)
        json.dump(out, open(os.path.join(a.out, "episodes.json"), "w"), indent=0)


def _link(trajs, rec, out_dir):
    """Save each trajectory's imagined moves' last chunks (``ep_<id>.npz``; the recorded states carry their slot,
    which is the trajectory's index)."""
    from vlmrl.wam.value_experts import last_chunks
    per = {i: [] for i in range(len(trajs))}
    first, n_moves = {}, {i: 0 for i in range(len(trajs))}
    for r in rec:
        pre, nxt, ch = last_chunks(r["states"], r["trace"])
        for k, s in enumerate(r["states"]):
            i = s["_slot"]
            first.setdefault(i, s)
            if pre[k] is not None:                   # moves without a chunk (stop_first) leave the state as it was
                per[i].append((pre[k], nxt[k], ch[k], float(r["extras"]["value"][k]),
                               float(r["extras"]["success_prob"][k]), n_moves[i]))
            n_moves[i] += 1
    for i, t in enumerate(trajs):
        mv, ep = per[i], t._ep
        ep["n_moves_recorded"], ep["n_moves_moving"] = n_moves[i], len(mv)
        if i not in first:
            ep["save"] = None
            continue
        d = {**_pack("start", [first[i]]), "text": np.asarray(first[i]["text"], np.float32)}
        ep["save"] = f"ep_{ep['id']:05d}.npz"
        if not mv:
            np.savez(os.path.join(out_dir, ep["save"]), **d)
            continue
        d.update({**_pack("move_pre", [m[0] for m in mv]), **_pack("move_next", [m[1] for m in mv]),
                  "move_chunk": np.stack([np.asarray(m[2], np.float32) for m in mv]),
                  "move_value": np.array([m[3] for m in mv]), "move_success": np.array([m[4] for m in mv]),
                  "move_index": np.array([m[5] for m in mv])})
        for k in ("pre_z", "pre_past", "pre_state", "next_z", "next_past", "next_state"):
            d[f"last_{k}"] = d[f"move_{k}"][-1:]
        d["last_chunk"] = d["move_chunk"][-1]
        np.savez(os.path.join(out_dir, ep["save"]), **d)


# ----------------------------------------------------------------------------- the real replay

def finisher_waypoints(wps, grip):
    """The demonstration's remaining waypoints from the first whose grip is the gripper's (LIBERO's sign)."""
    for i, (_, g) in enumerate(wps):
        if (g > 0) == (grip > 0):
            return wps[i:]
    return wps[-1:]


def run_replay(job):
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["MUJOCO_EGL_DEVICE_ID"] = str(job["gpu"])
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    a = job["args"]
    from vlmrl.flexpi.runtime import add_paths
    add_paths(a["repo"], a["libero_root"])
    import h5py
    from libero.libero import benchmark
    from libero_native_collect import Rows, native_env
    from libero_wam_collect import Expert

    from vlmrl.flexpi.libero_sim import Mover, close_env, eef, goal_entities, restore, waypoints
    from vlmrl.flexpi.server import VLM_TO_WORLD, budget
    from vlmrl.wam.native import SIZE, NativeTrace, save_native
    from vlmrl.wam.native_wam import NativeWAMRuntime
    suite, tid = job["suite"], job["task_id"]
    rt = NativeWAMRuntime(a["wam"], policy_steps=10, seed=job["seed"])
    env, text, _ = native_env(suite, tid, job["seed"])
    names = goal_entities(env)
    observe = rt.inputs_from_libero
    render = lambda c: np.asarray(env.env.sim.render(width=2 * SIZE, height=2 * SIZE, camera_name=c))
    rt.inputs_from_libero = lambda obs, e: observe({**obs, "agentview_image": render("agentview"),
                                                    "robot0_eye_in_hand_image": render("robot0_eye_in_hand")}, e)
    task = benchmark.get_benchmark_dict()[suite]().get_task(tid)
    f = h5py.File(os.path.join(a["hdf5_dir"], suite, f"{task.name}_demo.hdf5"))
    ks = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))
    to_world = lambda m, p: p + VLM_TO_WORLD @ m[:3] / 100.0
    libero_grip = lambda m: 0.0 if abs(m[3]) < 1e-6 else (1.0 if m[3] < 0 else -1.0)
    traces, results = [], []
    for ep in job["episodes"]:
        k, t = ep["demo"], ep["t"]
        states, ee, g = (f["data"][ks[k]]["states"][:], f["data"][ks[k]]["obs/ee_pos"][:],
                         f["data"][ks[k]]["actions"][:, 6])
        env.reset()
        o = restore(env, states[t], grip=float(g[t - 1]) if t > 0 else -1.0)
        grip0 = 1.0 if (t > 0 and g[t - 1] > 0) else -1.0
        wps = [(p, q) for p, q, i in waypoints(ee, g, index=True) if i > t]
        tr = NativeTrace(f"{suite}:{tid}", text, "policy_replay", {"policy_ok": 0, "demo": k, "start": t})
        rec = Rows(env, tr, names)
        rec.t = t
        rec.row(o)
        mover = Mover(env, text, "wamtrust", rt, max_steps=a["max_steps"])
        fin = Mover(env, text, "straight", max_steps=a["max_steps"])
        for m in (mover, fin):
            m._step = lambda x, m=m: (rec.step(x), setattr(m, "success", m.success or
                                                           bool(env.env._check_success())))[0]
        mover.grip = grip0
        ends, steps, done = [], 0, False
        for act in ep["actions"]:
            if act is None or done:
                break
            mv = np.asarray(act, np.float64)
            n = np.linalg.norm(mv[:3])
            if n > 15.0:
                mv[:3] *= 15.0 / n
            r = mover.move(o, to_world(mv, eef(o)), libero_grip(mv) or None)
            o, steps = r.obs, steps + r.steps
            ends.append(rec.t)
            done = bool(mover.success)
        cmd_success, t_cmd = done, rec.t
        n_fin = 0
        fin.grip = mover.grip
        ex = Expert(finisher_waypoints(wps, mover.grip))
        while not done and n_fin < a["finish_moves"] and steps < budget(suite):
            e = ex.move(eef(o), fin.grip)
            rr = fin.move(o, to_world(np.r_[np.clip(e[:3], -15.0, 15.0), e[3]], eef(o)), libero_grip(e) or None)
            o, steps, n_fin = rr.obs, steps + rr.steps, n_fin + 1
            done = bool(fin.success)
        rec.finish(fin.grip)
        t_succ = rec.t if done else None
        if done:                                    # the first success row of the trace
            sr = np.nonzero(tr.rows["success"])[0]
            t_succ = int(tr.rows["t"][sr[0]]) if len(sr) else rec.t
        tr.meta.update(move_end=ends[-1] if ends else t, finish_moves=n_fin if done else -1)
        traces.append(tr)
        results.append({"id": ep["id"], "success": bool(done), "cmd_success": bool(cmd_success),
                        "moves": n_fin if done else None, "move_ends": ends, "t_start": t,
                        "return": float(GAMMA ** max(0, t_succ - t_cmd)) if done else 0.0, "trace": len(traces) - 1})
    f.close()
    close_env(env)
    save_native(job["path"], traces, np.asarray(VLM_TO_WORLD, np.float32))
    for r in results:
        r["shard"] = os.path.basename(job["path"])
    return results


def cmd_replay(a):
    eps = json.load(open(os.path.join(a.dir, "episodes.json")))
    eps = [e for e in eps if e.get("demo", -1) >= 0 and any(x is not None for x in e["actions"])]
    by: dict = {}
    for e in eps:
        by.setdefault(e["env_name"], []).append(e)
    out_dir = os.path.join(a.dir, "native")
    os.makedirs(out_dir, exist_ok=True)
    jobs, gpus = [], [int(g) for g in a.gpus.split(",")]
    for name, es in sorted(by.items()):
        suite, tid = name.split(":")
        for i in range(0, len(es), a.per_shard):
            path = os.path.join(out_dir, f"{suite}_{int(tid):02d}_{i // a.per_shard:03d}.npz")
            jobs.append({"suite": suite, "task_id": int(tid), "episodes": es[i:i + a.per_shard], "path": path,
                         "seed": a.seed * 1009 + len(jobs), "args": vars(a)})
    for i, j in enumerate(jobs):
        j["gpu"] = gpus[i % len(gpus)]
    res_path = os.path.join(a.dir, "replay.json")
    results = json.load(open(res_path)) if os.path.exists(res_path) else []
    have = {r["shard"] for r in results}
    jobs = [j for j in jobs if os.path.basename(j["path"]) not in have]
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(a.workers, max(1, len(jobs))), maxtasksperchild=4) as pool:
        for k, rs in enumerate(pool.imap_unordered(run_replay, jobs)):
            results += rs
            json.dump(results, open(res_path, "w"))
            print(f"[{k + 1}/{len(jobs)}] {len(results)} episodes replayed, success "
                  f"{np.mean([r['success'] for r in results]):.3f}, {time.time() - t0:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("imagine")
    i.add_argument("--url", default="http://localhost:8021")
    i.add_argument("--model", default="Qwen/Qwen3.5-4B")
    i.add_argument("--adapter", default="")
    i.add_argument("--wam", required=True)
    i.add_argument("--scorer", default="")
    i.add_argument("--no-start-grip", dest="start_grip", action="store_false",
                   help="imagination with the gripper open at the start (as before the fix)")
    i.add_argument("--no-stop-first", dest="stop_first", action="store_false",
                   help="a move whose target is already within the trust ball still runs a chunk (as before the fix)")
    i.add_argument("--starts", required=True)
    i.add_argument("--tasks", required=True)
    i.add_argument("--task-meta", required=True)
    i.add_argument("--max-records", type=int, default=20000)
    i.add_argument("--n-starts", type=int, default=32)
    i.add_argument("--starts-per-batch", type=int, default=16)
    i.add_argument("--group", type=int, default=8)
    i.add_argument("--max-turns", type=int, default=4)
    i.add_argument("--temperature", type=float, default=1.0)
    i.add_argument("--reward", default="pref_wam_value_reach+0.05*grip_toggle")
    i.add_argument("--seed", type=int, default=0)
    i.add_argument("--out", required=True)
    r = sub.add_parser("replay")
    r.add_argument("--dir", required=True)
    r.add_argument("--wam", required=True)
    r.add_argument("--repo", default=os.path.expanduser("~/projects/flexpi_dev/flex-pi"))
    r.add_argument("--libero-root", required=True)
    r.add_argument("--hdf5-dir", required=True)
    r.add_argument("--max-steps", type=int, default=64)
    r.add_argument("--finish-moves", type=int, default=15)
    r.add_argument("--per-shard", type=int, default=16)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--gpus", default="0")
    r.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    {"imagine": cmd_imagine, "replay": cmd_replay}[a.cmd](a)


if __name__ == "__main__":
    main()
