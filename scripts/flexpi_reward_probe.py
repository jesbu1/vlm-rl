"""Which rewards rank single imagined moves right? The check before one-step offline VLM-RL through the action-
conditioned Flex-π (``vlmrl.flexpi.wam``, ``env=libero_wam``).

From start states of held-out demonstrations (``scripts/flexpi_starts.py``; ``--demos``, not the training starts),
several moves: the waypoint expert's (``ref_action``) and perturbations of it (turned 90 or 180 degrees about the
vertical, half or one and a half its length, a random 5-15 cm move, the other grip). Each becomes the trust-steered
Flex-π chunk the world model's server would make, and is

* executed in the simulator from the restored start state (then the grip change, re-steered from the real
  observation): the ground truth, how far the outcome is from the demonstration's state where the expert's move ends
  (hand, goal objects, finger opening; cm);
* imagined by the world model (``ImaginedLibero.advance``, the training code).

A pair is two moves from the same state whose true outcomes differ by at least ``--min-gap`` cm; a reward ranks it
right when the truly better move scores higher (a tie counts half). ``expert_wins``: per perturbation, how often the
expert's move scores higher than it (and, for ``truth_neg``, ends closer to the reference). The rewards (``vlmrl.flexpi.wam.SCORES``) are
computed on the imagined outcome (``wam``) and on the real one (``real``, the ceiling), and ``action_align`` from the
move alone. Also the world model's fidelity: the PSNR of the imagined agentview to the real outcome of its own move
against another move's. ``judge`` (this repo's environment, a vLLM server): VLM judges on the pairs' outcome frames.

    python scripts/flexpi_reward_probe.py pairs $FP --adapter wm_lora.pt --libero-root <LIBERO> \\
        --starts data/libero_starts --demos 45-49 --out runs/reward_probe
    python scripts/flexpi_reward_probe.py judge --out runs/reward_probe --vllm_url http://localhost:8000 --judges ab,rlvlmf
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

MOVES = ("expert", "turn90", "turn180", "half", "longer", "random", "other_grip")


def perturb(ref: np.ndarray, kind: str, rng, max_delta: float = 15.0) -> np.ndarray:
    """A move (VLM frame cm + grip) derived from the expert's ``ref``."""
    a = np.array(ref, np.float64)
    c, s = (0.0, 1.0) if kind == "turn90" else (-1.0, 0.0)
    if kind in ("turn90", "turn180"):
        a[:2] = [c * a[0] - s * a[1], s * a[0] + c * a[1]]
    elif kind == "half":
        a[:3] *= 0.5
    elif kind == "longer":
        a[:3] *= 1.5
    elif kind == "random":
        v = rng.normal(size=3)
        a[:3] = v / np.linalg.norm(v) * rng.uniform(5.0, 15.0)
    elif kind == "other_grip":
        a[3] = -a[3]
    n = np.linalg.norm(a[:3])
    if n > max_delta:
        a[:3] *= max_delta / n
    return a


def action_align(a, ref, sigma: float = 2.0, grip_weight: float = 0.25, max_delta: float = 10.0) -> float:
    """``vlmrl.rewards.action_alignment``'s per-turn score."""
    clip = lambda v: v * (max_delta / max(np.linalg.norm(v), max_delta))
    d = float(np.linalg.norm(clip(np.asarray(a[:3])) - clip(np.asarray(ref[:3]))))
    return (1 - grip_weight) * float(np.exp(-0.5 * (d / sigma) ** 2)) + grip_weight * float(np.sign(a[3]) == np.sign(ref[3]))


def truth_cm(hand, goal_pos, fingers, ref_state, ref_goal_pos) -> float:
    """Distance (cm) of an outcome to the reference state: hand + goal objects and targets + gripper opening."""
    return 100.0 * (np.linalg.norm(hand - ref_state[:3]) + np.linalg.norm(goal_pos - ref_goal_pos, axis=-1).sum()
                    + 2 * abs(fingers - ref_state[6]))


def psnr(x, y) -> float:
    m = np.mean((x.astype(np.float32) - y.astype(np.float32)) ** 2)
    return float(10 * np.log10(255.0 ** 2 / max(m, 1e-6)))


def expert_wins(rows: list[dict], key: str) -> dict:
    """Per perturbation, how often the expert's move scores higher than it from the same state (a tie counts half)."""
    by = defaultdict(dict)
    for r in rows:
        by[r["state"]][r["move"]] = r[key]
    out = {}
    for m in MOVES[1:]:
        h = [1.0 if v["expert"] > v[m] else 0.5 if v["expert"] == v[m] else 0.0 for v in by.values() if m in v]
        out[m] = round(float(np.mean(h)), 3) if h else float("nan")
    out["all"] = round(float(np.mean([out[m] for m in MOVES[1:]])), 3)
    return out


def pair_accuracy(rows: list[dict], key: str, min_gap: float) -> dict:
    """Over move pairs of the same state with true outcomes ``min_gap`` cm apart: how often the better scores higher."""
    by = defaultdict(list)
    for r in rows:
        by[r["state"]].append(r)
    hits, per_move = [], defaultdict(list)
    for rs in by.values():
        for i, a in enumerate(rs):
            for b in rs[i + 1:]:
                if abs(a["truth"] - b["truth"]) < min_gap:
                    continue
                good, bad = (a, b) if a["truth"] < b["truth"] else (b, a)
                h = 1.0 if good[key] > bad[key] else 0.5 if good[key] == bad[key] else 0.0
                hits.append(h)
                per_move[f"{good['move']}>{bad['move']}"].append(h)
    return {"accuracy": float(np.mean(hits)) if hits else float("nan"), "pairs": len(hits),
            "per_pair_kind": {k: round(float(np.mean(v)), 3) for k, v in sorted(per_move.items()) if len(v) >= 5}}


def pairs(a):
    from vlmrl.flexpi.libero_sim import eef, entity_pos, libero_task, pick_place_goals, restore
    from vlmrl.flexpi.runtime import FlexPi
    from vlmrl.flexpi.steer import Steer
    from vlmrl.flexpi.wam import GRIP_STEPS, SCORES, ImaginedLibero, obs_of
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from flexpi_starts import frames
    rng = np.random.default_rng(a.seed)
    fp = FlexPi(a.repo, a.ckpt, intrinsics=a.intrinsics, libero_root=a.libero_root, adapter=a.adapter or None)
    w = ImaginedLibero(fp, a.starts, value=a.value or None)
    index = json.load(open(os.path.join(a.starts, "index.json")))["tasks"]
    lo, _, hi = a.demos.partition("-")
    keep = range(int(lo), int(hi or lo) + 1)
    rows, shots = [], []
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    for task, recs in sorted(index.items()):
        recs = [r for r in recs if r["demo"] in keep]
        if not recs:
            continue
        suite, tid = task.split(":")
        env, text, _ = libero_task(suite, int(tid), hard_reset=False)
        env.reset()
        goals = pick_place_goals(env)
        d = w.task(task)
        for r in [recs[int(i)] for i in rng.choice(len(recs), size=min(a.states, len(recs)), replace=False)]:
            i = r["index"]
            ref = np.array(r["ref_action"])
            moves = {k: perturb(ref, k, rng) for k in MOVES}
            ids = [w.start(task, i, text) for _ in moves]
            disp, n, old, grip = w.plan(ids, np.stack(list(moves.values())))
            k = np.ceil(n / 4).astype(int)
            ch = w.chunks_for(ids, disp, n, old)
            # the simulator: the same first chunk from the restored state, then the grip change re-steered from there
            real = []
            for j, kind in enumerate(moves):
                obs = restore(env, d["sim_state"][i][:len(env.get_sim_state())], grip=float(d["grip_cmd"][i]))
                for act in ch[j][:4 * k[j]]:
                    obs, *_ = env.step(act.tolist())
                if grip[j] != old[j]:
                    st = Steer(disp=np.zeros((1, 3)), n=np.array([GRIP_STEPS]), grip=np.array([grip[j]]), method="trust",
                               seg=None, radius=w.radius)
                    c2 = fp.chunks([fp.inputs_from_libero(obs, env)], [fp.prompt(text)], st)[0]
                    for act in c2[:GRIP_STEPS]:
                        obs, *_ = env.step(act.tolist())
                gp = np.array([p for o, q in goals for p in (entity_pos(env, o), entity_pos(env, q))])
                real.append((frames(obs, env), truth_cm(eef(obs), gp, obs["robot0_gripper_qpos"][0], d["ref_state"][i],
                                                        d["ref_goal_pos"][i])))
            w.advance(ids, ch, old, k)
            w.toggle(ids, grip)
            imag = [w.slots.pop(s) for s in ids]
            sc_w = w.scores(imag, [task] * len(ids), [i] * len(ids))
            sc_r = w.scores([x[0] for x in real], [task] * len(ids), [i] * len(ids))
            state = f"{task}#{i}"
            for j, kind in enumerate(moves):
                row = {"state": state, "task": task, "move": kind, "truth": real[j][1], "truth_neg": -real[j][1],
                       "action_align": action_align(moves[kind], ref),
                       "psnr_own": psnr(imag[j]["agent"], real[j][0]["agent"]),
                       "psnr_other": float(np.mean([psnr(imag[j]["agent"], real[q][0]["agent"])
                                                    for q in range(len(moves)) if q != j]))}
                row.update({f"wam/{s}": float(sc_w[s][j]) for s in SCORES})
                row.update({f"real/{s}": float(sc_r[s][j]) for s in SCORES})
                rows.append(row)
                shots.append({"state": state, "move": kind, "instruction": text, "truth": real[j][1],
                              "start": obs_of(d, i)["agent"][:, ::-1], "real": real[j][0]["agent"][:, ::-1],
                              "wam": imag[j]["agent"][:, ::-1]})
        env.close()
        print(f"{task}: {len(rows)} moves so far, {time.time() - t0:.0f}s", flush=True)
    keys = ["action_align"] + [f"{c}/{s}" for c in ("wam", "real") for s in SCORES]
    res = {"adapter": a.adapter or None, "states": len({r["state"] for r in rows}), "moves": len(rows),
           "min_gap_cm": a.min_gap, "rewards": {k: pair_accuracy(rows, k, a.min_gap) for k in keys},
           "expert_wins": {k: expert_wins(rows, k) for k in keys + ["truth_neg"]},
           "fidelity": {"psnr_own": float(np.mean([r["psnr_own"] for r in rows])),
                        "psnr_other": float(np.mean([r["psnr_other"] for r in rows])),
                        "own_closer": float(np.mean([r["psnr_own"] > r["psnr_other"] for r in rows]))},
           "truth_cm_by_move": {m: float(np.mean([r["truth"] for r in rows if r["move"] == m])) for m in MOVES}}
    json.dump(res, open(os.path.join(a.out, "pairs.json"), "w"), indent=1)
    json.dump(rows, open(os.path.join(a.out, "rows.json"), "w"))
    np.savez_compressed(os.path.join(a.out, "shots.npz"), **{k: np.array([s[k] for s in shots]) for k in shots[0]})
    for k, v in res["rewards"].items():
        print(f"{k:24s} accuracy {v['accuracy']:.3f} over {v['pairs']} pairs; expert wins {res['expert_wins'][k]}")
    print("truth: expert closer than", res["expert_wins"]["truth_neg"])
    print("fidelity", res["fidelity"], "\ntruth by move", res["truth_cm_by_move"])


def judge(a):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from probe_judge import traj, vlm_judge

    from vlmrl.vllm_client import VLLMServerGenerator
    with np.load(os.path.join(a.out, "shots.npz")) as z:
        d = {k: z[k] for k in z.files}                       # each array once (indexing the archive re-reads it)
    rows = [{k: d[k][j] for k in d} for j in range(len(d["state"]))]
    by = defaultdict(list)
    for j, r in enumerate(rows):
        by[str(r["state"])].append(j)
    prs = []
    for js in by.values():
        for x, i in enumerate(js):
            for j in js[x + 1:]:
                if abs(float(rows[i]["truth"]) - float(rows[j]["truth"])) >= a.min_gap:
                    prs.append((i, j) if rows[i]["truth"] < rows[j]["truth"] else (j, i))
    gen = VLLMServerGenerator(a.vllm_url, a.model, os.path.join(a.out, "unused_adapters"),
                              chat_template_kwargs={"enable_thinking": False}, request_timeout=1800.0)
    path = os.path.join(a.out, "judge.json")
    res = json.load(open(path)) if os.path.exists(path) else {"model": a.model, "pairs": len(prs), "results": {}}
    for name in [j for j in a.judges.split(",") if j]:
        jd = vlm_judge(name, a.max_new_tokens)
        jd.bind(generator=gen)
        for cond in ("wam", "real"):
            ep = lambda j: traj({"frames": [rows[j]["start"], rows[j][cond]], "success": False,
                                 "instruction": str(rows[j]["instruction"])}, str(rows[j]["state"]))
            ab = [(ep(g), ep(b)) for g, b in prs]
            t0 = time.time()
            fwd = np.asarray(jd.compare(ab), float)
            rev = np.asarray(jd.compare([(y, x) for x, y in ab]), float)
            p = (fwd + (1 - rev)) / 2
            acc = float(np.mean([1.0 if x > 0.5 else 0.5 if x == 0.5 else 0.0 for x in p]))
            res["results"][f"{cond}/{name}"] = {"accuracy": acc, "tie_rate": float(np.mean(p == 0.5)),
                                                "seconds": round(time.time() - t0, 1)}
            print(f"{cond}/{name}: accuracy {acc:.3f} ties {float(np.mean(p == 0.5)):.2f} over {len(prs)} pairs",
                  flush=True)
            json.dump(res, open(path, "w"), indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("pairs")
    q.add_argument("--repo", required=True)
    q.add_argument("--ckpt", required=True)
    q.add_argument("--intrinsics", required=True)
    q.add_argument("--libero-root", default=None)
    q.add_argument("--adapter", default="", help="the world-model LoRA (scripts/flexpi_wm_train.py)")
    q.add_argument("--starts", required=True, help="scripts/flexpi_starts.py's output")
    q.add_argument("--value", default="", help="scripts/flexpi_value.py's head (the value score)")
    q.add_argument("--demos", default="45-49", help="demonstrations to start from (not the training starts)")
    q.add_argument("--states", type=int, default=6, help="start states per task")
    q.add_argument("--min-gap", type=float, default=2.0, help="cm between a pair's true outcomes")
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--out", required=True)
    j = sub.add_parser("judge")
    j.add_argument("--out", required=True, help="the pairs step's output directory")
    j.add_argument("--min-gap", type=float, default=2.0)
    j.add_argument("--model", default="Qwen/Qwen3.5-4B")
    j.add_argument("--vllm_url", default="http://localhost:8000")
    j.add_argument("--judges", default="ab,rlvlmf")
    j.add_argument("--max_new_tokens", type=int, default=16)
    a = p.parse_args()
    pairs(a) if a.cmd == "pairs" else judge(a)


if __name__ == "__main__":
    main()
