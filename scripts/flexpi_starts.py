"""Start states for one-step offline VLM-RL on LIBERO (``env=libero_wam``): states of the training tasks' recorded
demonstrations (LIBERO's hdf5 files), rendered once. Runs in Flex-π's environment; the simulator only renders recorded
states (the physics never steps).

Per state (every ``--every`` steps of every demonstration): the agentview and wrist frames and depth (the dataset's
orientation, as Flex-π reads them), the 8-D state, the simulator state, what the VLM is told (gripper, the goal objects
relative to the hand), and the waypoint expert's move from there (``vlmrl.flexpi.libero_sim.expert_step``: the
``bc_steps`` expert, as ``ref_action`` in the VLM's frame). Its reference future: the same demonstration where that
move ends (after the fingers moved, for a grip change: ``GRIP_HOLD``; frames, depth, state, goal objects), the steps
from both to the demonstration's end (``to_end``, ``ref_to_end``: the value targets of ``scripts/flexpi_value.py``),
and the demonstration's final frame (a success). One ``<suite>_<id>.npz``
per task, and ``index.json`` (the text fields, for the trainer's sampler).

    python scripts/flexpi_starts.py --repo <flex-pi> --libero-root <LIBERO> --hdf5-dir <hdf5> \\
        --tasks libero_spatial:0-6 libero_object:0-6 --every 20 --out data/libero_starts
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


GRIP_HOLD = 12          # steps for the fingers to close or open (the simulator's grip change, 10 steps)


def frames(obs, env) -> dict:
    from experiments.libero.libero_utils import get_libero_image, get_libero_per_cam_depth_uint16_mm, quat2axisangle

    from vlmrl.flexpi.runtime import clip_depth
    img, dep = get_libero_image(obs), get_libero_per_cam_depth_uint16_mm(clip_depth(obs), env)
    state = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                            obs["robot0_gripper_qpos"]]).astype(np.float32)
    return {"agent": img["image"], "wrist": img["wrist_image"], "depth_a": dep["image"], "depth_w": dep["wrist_image"],
            "state": state}


def build_task(args) -> dict:
    """One task's start states (written to ``<out>/<suite>_<id>.npz``); returns its index entries."""
    repo, root, hdf5, suite, tid, every, out, gpu, max_demos = args
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "2"
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu)   # as the server's workers
    import h5py

    from vlmrl.flexpi.libero_sim import eef, entity_pos, expert_step, libero_task, pick_place_goals, restore
    from vlmrl.flexpi.runtime import add_paths
    from vlmrl.flexpi.server import VLM_TO_WORLD, goal_objects
    add_paths(repo, root)
    from libero.libero import benchmark
    env, text, _ = libero_task(suite, tid, hard_reset=False)
    env.reset()
    goals = pick_place_goals(env)
    name = benchmark.get_benchmark_dict()[suite]().get_task(tid).name
    base = "_".join(suite.split("_")[:2])
    rec, finals, index = {}, {}, []
    add = lambda d, k, v: d.setdefault(k, []).append(v)
    with h5py.File(os.path.join(hdf5, base, f"{name}_demo.hdf5")) as f:
        demos = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))[:max_demos]
        for k, dk in enumerate(demos):
            states, ee, grip = f["data"][dk]["states"][:], f["data"][dk]["obs/ee_pos"][:], f["data"][dk]["actions"][:, 6]
            fin = frames(restore(env, states[-1]), env)
            for key, v in fin.items():
                add(finals, key, v)
            for t in range(0, len(states) - 8, every):
                d, g, i = expert_step(ee, grip, t)
                was = 1.0 if grip[max(t - 1, 0)] > 0 else -1.0
                if g != was:                          # a grip change: the reference is after the fingers moved
                    i = min(i + GRIP_HOLD, len(states) - 1)
                obs = restore(env, states[t])
                now = frames(obs, env)
                hand = eef(obs)
                gs = [(entity_pos(env, o), entity_pos(env, q)) for o, q in goals]
                objs = goal_objects(zip(goals, gs), hand)
                ref_obs = restore(env, states[i])
                ref = frames(ref_obs, env)
                ref_gs = [(entity_pos(env, o), entity_pos(env, q)) for o, q in goals]
                for key, v in now.items():
                    add(rec, key, v)
                for key, v in ref.items():
                    add(rec, "ref_" + key, v)
                add(rec, "sim_state", states[t])
                add(rec, "goal_pos", np.array([p for pq in gs for p in pq], np.float32))
                add(rec, "ref_goal_pos", np.array([p for pq in ref_gs for p in pq], np.float32))
                add(rec, "demo", k)
                add(rec, "t", t)
                add(rec, "ref_t", i)
                add(rec, "to_end", len(states) - 1 - t)
                add(rec, "grip_cmd", was)                                    # the last commanded grip (+1 close)
                add(rec, "ref_to_end", len(states) - 1 - i)
                ref_action = np.r_[VLM_TO_WORLD.T @ d * 100.0, -g]          # VLM: cm in its frame, grip < 0 close
                index.append({"task": f"{suite}:{tid}", "index": len(rec["t"]) - 1, "demo": k, "t": t, "ref_t": i,
                              "instruction": text, "ref_action": [round(float(x), 3) for x in ref_action],
                              "state": [round(float(x), 3) for x in
                                        np.r_[hand * 100.0, np.clip(obs["robot0_gripper_qpos"][0] / 0.04, 0, 1)]],
                              "objects": [{"name": o["name"], "offset": [round(float(x), 2) for x in o["offset"]]}
                                          for o in objs]})
    sim_len = max(len(s) for s in rec["sim_state"])
    rec["sim_state"] = [np.pad(s, (0, sim_len - len(s))) for s in rec["sim_state"]]
    arrays = {k: np.stack(v) for k, v in rec.items()}
    arrays.update({"final_" + k: np.stack(v) for k, v in finals.items()})
    np.savez_compressed(os.path.join(out, f"{suite}_{tid}.npz"), **arrays)
    env.close()
    print(f"{suite}:{tid} {len(index)} states from {len(demos)} demonstrations", flush=True)
    return {"task": f"{suite}:{tid}", "records": index}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True, help="the Flex-π checkout (its LIBERO helpers)")
    p.add_argument("--libero-root", default=None)
    p.add_argument("--hdf5-dir", required=True)
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--every", type=int, default=20, help="steps between start states")
    p.add_argument("--max-demos", type=int, default=None, help="the first demonstrations of each task only")
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--gpus", default="0", help="render GPUs (cycled over the tasks)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    import multiprocessing as mp

    from vlmrl.envs.libero import parse_tasks
    os.makedirs(a.out, exist_ok=True)
    gpus = [int(g) for g in a.gpus.split(",")]
    jobs = [(a.repo, a.libero_root, a.hdf5_dir, s, t, a.every, a.out, gpus[i % len(gpus)], a.max_demos)
            for i, (s, t) in enumerate(parse_tasks(a.tasks))]
    with mp.get_context("spawn").Pool(a.procs) as pool:
        res = pool.map(build_task, jobs, chunksize=1)
    json.dump({"every": a.every, "tasks": {r["task"]: r["records"] for r in res}}, open(os.path.join(a.out, "index.json"), "w"))
    print(sum(len(r["records"]) for r in res), "start states")


if __name__ == "__main__":
    main()
