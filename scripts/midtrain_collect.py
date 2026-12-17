"""Collect mid-training episodes: the waypoint expert of every training task's demonstrations 0-44 through the exact
text protocol (``env=libero``'s observations), with exact scene facts every turn (``vlmrl.flexpi.facts``). The
corpus builders (``vlmrl.midtrain.corpus``) turn them into motion-reasoning transcripts and perception
question-answer samples. Two sources:

* ``--source demos``: the recorded demonstrations themselves. Each turn of the waypoint expert's plan along the
  recorded path (``libero_sim.demo_plan``) starts from the recorded state there (restored, fingers as commanded, then
  rendered; no physics), its command the displacement to where the demonstration is at the turn's end. Every
  demonstration succeeds, so every task is covered (articulated ones too); the hand's orientation is the
  demonstration's.
* ``--source straight``: the same expert executed by the straight-line controller from each demonstration's initial
  scene, exactly as behaviour cloning and evaluation run (fixed hand orientation, the controller's own "Last move",
  closed-loop states); it fails where a task needs a rotation or a contact (drawers, the stove).

Needs a running simulator server (``vlmrl.flexpi.server --method straight``; no Flex-π model is loaded). One shard per
task in ``--out``: ``<suite>_<task>.npz`` (PNG bytes of every observation, 256x256 upright agentview: ``png`` +
``offsets``) and ``<suite>_<task>.jsonl`` (one episode per line: the start, every turn's state / extras / expert move /
result, and the final observation). Tasks already in ``--out`` are skipped, so a re-run resumes.

    python scripts/midtrain_collect.py --url http://localhost:8795 --source demos --out data/mid/demos      # 122 tasks
    python scripts/midtrain_collect.py --url http://localhost:8795 --source straight --out data/mid/straight
    python scripts/midtrain_collect.py --url ... --tasks libero_spatial:0-1 --demos 2 --out /tmp/smoke
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time

import numpy as np

VLM_TO_WORLD = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def png(img) -> bytes:
    from PIL import Image
    f = io.BytesIO()
    Image.fromarray(np.asarray(img, np.uint8)).save(f, format="PNG")
    return f.getvalue()


def jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return x


def obs_record(o, frames: list) -> dict:
    frames.append(png(o.image))
    return {"frame": len(frames) - 1, "state": jsonable(o.state), "extras": jsonable(o.extras or {})}


def _starts(url, tasks, demos):
    from vlmrl.envs.remote import Client
    from vlmrl.midtrain.tasks import check_allowed
    instr = Client(url).call("/tasks", {"tasks": [list(t) for t in tasks]})["instructions"]
    out = []
    for s, t in tasks:
        for k in range(demos):
            check_allowed(s, t, k)
            out.append({"suite": s, "task_id": t, "demo": k, "controller": "straight", "facts": True,
                        "all_goals": True, "env_name": f"{s}:{t}", "instruction": instr[f"{s}:{t}"]})
    return out


def collect_straight(url: str, tasks, demos: int, max_turns: int, group: str):
    """Straight-line executions of ``tasks`` x demonstrations 0..demos-1 (one rollout for all), as ``{task:
    (records, frames)}``."""
    from vlmrl.envs.remote import RemoteVecEnv
    starts = _starts(url, tasks, demos)
    env = RemoteVecEnv(url, group=group)
    frames = {f"{s}:{t}": [] for s, t in tasks}
    obs = env.reset(starts)
    recs = [{"source": "straight", "start": st, "turns": [], "success": False, "end": "max_turns"} for st in starts]
    cur = [obs_record(o, frames[st["env_name"]]) for o, st in zip(obs, starts)]
    active = list(range(len(starts)))
    for _ in range(max_turns):
        if not active:
            break
        moves = env.client.call("/env/expert", {"ids": active, "session": env.session})["actions"]
        go, acts = [], []
        for k, a in zip(active, moves):
            a = np.asarray(a, np.float64)
            if not np.any(a):                         # the expert has no waypoint left: the episode is over
                recs[k]["end"] = "expert_done"
                recs[k]["final"] = cur[k]
                continue
            go.append(k)
            acts.append(a)
        if not go:
            break
        res = env.step(go, acts)
        still = []
        for k, a, r in zip(go, acts, res):
            nxt = obs_record(r.obs, frames[starts[k]["env_name"]])
            recs[k]["turns"].append({**cur[k], "action": a.tolist(), "reward": r.reward, "info": jsonable(r.info)})
            cur[k] = nxt
            if r.info.get("success"):
                recs[k]["success"], recs[k]["end"] = True, "success"
            if r.terminated or r.truncated:
                recs[k]["final"] = nxt
                if recs[k]["end"] == "max_turns":
                    recs[k]["end"] = "terminated"
            else:
                still.append(k)
        active = still
    for k in active:
        recs[k]["final"] = cur[k]
    return {f"{s}:{t}": ([r for r in recs if r["start"]["env_name"] == f"{s}:{t}"], frames[f"{s}:{t}"])
            for s, t in tasks}


def demo_episode(start: dict, plan: dict, obs: list, frames: list) -> dict:
    """One demonstration's record from its turns' rendered start states (``obs``: one per plan turn, then the final
    state). Each turn's "Last move" is the recorded hand displacement since the previous turn, its step count the
    demonstration's step, and every goal entity's ``lift`` is relative to the demonstration's first state."""
    recs = [obs_record(o, frames) for o in obs]
    z0 = {e["key"]: e["pos"][2] for e in recs[0]["extras"]["facts"]["entities"]}
    t_all = list(plan["t"]) + [plan["T"] - 1]
    for j, r in enumerate(recs):
        ex = r["extras"]
        hand = np.asarray(r["state"][:3], float)
        prev = np.asarray(recs[j - 1]["state"][:3], float) if j else hand
        ex["moved"] = (VLM_TO_WORLD.T @ (hand - prev)).tolist()
        ex["steps"] = int(t_all[j])
        for e in ex["facts"]["entities"]:
            e["lift"] = float(e["pos"][2] - z0.get(e["key"], e["pos"][2]))
    moves = np.asarray(plan["moves"], float).reshape(-1, 4)
    turns = [{**recs[j], "action": moves[j].tolist(), "reward": 0.0,
              "info": {"success": False, "steps": int(plan["t_next"][j])}} for j in range(len(moves))]
    final = recs[-1]
    ok = bool(final["extras"]["facts"]["success"])
    if turns:
        turns[-1]["info"]["success"] = ok
        turns[-1]["reward"] = float(ok)
    return {"source": "demos", "start": start, "turns": turns, "final": final, "success": ok,
            "end": "success" if ok else "demo_end"}


def collect_demos(url: str, tasks, demos: int, group: str):
    """Recorded-state episodes of ``tasks`` x demonstrations 0..demos-1, one reset per task (every turn's start
    state is a slot), as ``{task: (records, frames)}``."""
    from vlmrl.envs.remote import RemoteVecEnv
    starts = _starts(url, tasks, demos)
    env = RemoteVecEnv(url, group=group)
    plans = env.client.call("/env/demo_plan", {"demos": [[s["suite"], s["task_id"], s["demo"]] for s in starts]})
    plans = plans["plans"]
    out = {}
    for s, t in tasks:
        name = f"{s}:{t}"
        mine = [(st, pl) for st, pl in zip(starts, plans) if st["env_name"] == name]
        slots = [{**st, "t": int(x)} for st, pl in mine for x in list(pl["t"]) + [pl["T"] - 1]]
        obs = env.reset(slots)
        frames, recs, i = [], [], 0
        for st, pl in mine:
            n = len(pl["t"]) + 1
            recs.append(demo_episode(st, pl, obs[i:i + n], frames))
            i += n
        out[name] = (recs, frames)
    return out


def save(out_dir: str, name: str, recs, frames):
    """``<name>.npz``: ``png`` (every frame's PNG bytes, concatenated, uint8) and ``offsets`` (frame i is
    ``png[offsets[i]:offsets[i + 1]]``); ``<name>.jsonl``: the episodes. Written atomically."""
    base = os.path.join(out_dir, name.replace(":", "_"))
    off = np.zeros(len(frames) + 1, np.int64)
    off[1:] = np.cumsum([len(f) for f in frames])
    with open(base + ".tmp.npz", "wb") as f:
        np.savez(f, png=np.frombuffer(b"".join(frames), np.uint8), offsets=off)
    with open(base + ".jsonl.tmp", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    os.replace(base + ".tmp.npz", base + ".npz")
    os.replace(base + ".jsonl.tmp", base + ".jsonl")


def main():
    from vlmrl.envs.libero import parse_tasks
    from vlmrl.midtrain.tasks import TRAIN_DEMOS, training_tasks
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://localhost:8795")
    p.add_argument("--source", choices=("demos", "straight"), default="straight")
    p.add_argument("--tasks", nargs="*", default=None, help="suite:ids specs (default: the 122 training tasks)")
    p.add_argument("--demos", type=int, default=TRAIN_DEMOS)
    p.add_argument("--tasks-per-batch", type=int, default=12, help="at most 2 x the server's workers")
    p.add_argument("--max-turns", type=int, default=48, help="straight: turns per episode")
    p.add_argument("--group", default="mid_collect")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tasks = parse_tasks(a.tasks) if a.tasks else training_tasks()
    todo = [t for t in tasks if not os.path.exists(os.path.join(a.out, f"{t[0]}_{t[1]}.jsonl"))]
    print(f"{a.source}: {len(tasks)} tasks, {len(todo)} to collect", flush=True)
    for i in range(0, len(todo), a.tasks_per_batch):
        batch = todo[i:i + a.tasks_per_batch]
        t0 = time.time()
        out = (collect_demos(a.url, batch, a.demos, a.group) if a.source == "demos" else
               collect_straight(a.url, batch, a.demos, a.max_turns, a.group))
        for name, (recs, frames) in out.items():
            save(a.out, name, recs, frames)
            succ = np.mean([r["success"] for r in recs])
            turns = np.mean([len(r["turns"]) for r in recs])
            print(f"{name}: {len(recs)} episodes, success {succ:.2f}, {turns:.1f} turns, {len(frames)} frames",
                  flush=True)
        print(f"batch {i // a.tasks_per_batch + 1}: {len(batch)} tasks in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
