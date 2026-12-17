"""Flex-π and LIBERO behind HTTP for the trainer (``vlmrl.envs.remote``). Runs in Flex-π's environment:

    PYTHONPATH=<this repo> python -m vlmrl.flexpi.server --repo <flex-pi> --ckpt <step_N.pt> --intrinsics <json> \\
        --libero-root <LIBERO-PRO> --hdf5-dir <LIBERO hdf5 demos> --workers 20 --port 8765

``/env/*``: the real LIBERO simulator as a ``VecEnv`` whose actions are the VLM's turn-level moves ``(dx, dy, dz cm,
grip)`` in the camera-aligned frame of ``vlmrl.envs.libero`` (+dx right in the image, +dy away from the camera, +dz
up; grip < 0 close, > 0 open, 0 keep). Each move is executed by Flex-π's steered chunks (``--method``, default
``trust``; ``straight`` = LIBERO's controller straight at the target), re-steered every ``--replan`` steps.

The simulators run in ``--workers`` processes (MuJoCo's physics, ~23 ms per control step, is the CPU cost), Flex-π in
this one. A slot (one episode) is a simulator state, not a simulator: a worker keeps at most ``--envs-per-worker``
LIBERO envs (one per task, least recently used first out) and swaps each slot's state in before advancing it, so any
number of slots fits in a fixed number of envs (each costs ~0.5 GB of GPU memory for its renderer). Workers send
Flex-π's chunk requests here as they arise; the main loop answers them in batches of ``--max-batch`` while the
workers keep stepping the slots already answered.

Clients name a ``session`` (``RemoteVecEnv`` uses one per instance) and a ``group``; a reset ends the other sessions
of its group (one rollout at a time per client), so give the trainer a single eval set (``vlmrl.envs.libero``'s
balanced eval sampler covers many tasks); another group (a data collection) can share the server. ``/env/expert``: the move toward the slot's next demonstration waypoint (for behaviour cloning). ``/env/demo_plan``: the
waypoint expert's turns along recorded demonstrations (the start step and move of each; mid-training transcripts).
Start states: ``{"suite", "task_id", "init": i}`` (the benchmark's i-th start state, optionally ``"expert_demo": k``,
the k-th demonstration retargeted to it) or ``{"suite", "task_id", "demo": k}`` (the k-th hdf5 demonstration's initial
scene, or with ``"t"`` its recorded state at step t; its remaining waypoints are the expert); ``"controller"``
overrides ``--method`` for that slot (e.g. ``straight`` for cheap expert episodes); ``"all_goals": true`` lists every
goal entity in the object lines (also those of ``open`` / ``close`` / ``turnon`` goals: a drawer, the stove; only
tasks with such goals change); ``"facts": true`` adds ``extras["facts"]``, exact scene facts for mid-training labels
(``vlmrl.flexpi.facts``: contacts, the held object, goal predicates, image points and boxes).

Observations also carry the task's goal objects relative to the hand (``objects``: name + offset in the move frame,
cm; LIBERO's object-state observation, for the objects of the BDDL goal), and ``info["goal_progress"]``: how much of
the goal objects' initial distance to their targets has been closed (mean over the goals, clipped to [0, 1]).
"""
from __future__ import annotations

import argparse
import collections
import os
import re
import time
from multiprocessing.connection import wait

import numpy as np

# the VLM's move frame (vlmrl.envs.libero) -> LIBERO's world frame: the agentview camera looks along -x
VLM_TO_WORLD = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
SUITE_STEPS = {"libero_spatial": 400, "libero_object": 400, "libero_goal": 400, "libero_10": 700, "libero_90": 700}


def vlm_image(obs, size: int = 256) -> np.ndarray:
    """The agentview frame upright and unmirrored (robosuite renders it upside down)."""
    img = np.ascontiguousarray(obs["agentview_image"][::-1])
    if img.shape[0] != size:
        from PIL import Image
        img = np.asarray(Image.fromarray(img).resize((size, size), Image.BILINEAR))
    return img


def readable(name: str) -> str:
    """A BDDL entity name as words: ``akita_black_bowl_1`` -> ``akita black bowl``, ``basket_1_contain_region`` ->
    ``basket``."""
    name = re.sub(r"_\d+(_.*)?$", "", name)
    return name.replace("_", " ")


def goal_objects(goal_state, hand: np.ndarray) -> list[dict]:
    """The VLM's object lines: each goal object and target (``[(obj_pos, target_pos)]``, the BDDL goal's) relative to
    the hand, named in words, in the move frame (cm)."""
    objs = []
    for (on, tn), (op, tp) in goal_state:
        for name, pos in ((on, op), (tn, tp)):
            if readable(name) not in [x["name"] for x in objs]:
                objs.append({"name": readable(name), "offset": (VLM_TO_WORLD.T @ (pos - hand) * 100.0).astype(np.float32)})
    return objs


def entity_objects(entities, hand: np.ndarray) -> list[dict]:
    """``goal_objects`` for a list of ``(BDDL name, position)``: every goal entity relative to the hand, named in
    words (one line per distinct name), in the move frame (cm)."""
    objs = []
    for name, pos in entities:
        if readable(name) not in [x["name"] for x in objs]:
            objs.append({"name": readable(name), "offset": (VLM_TO_WORLD.T @ (pos - hand) * 100.0).astype(np.float32)})
    return objs


def goal_names(env) -> tuple[str | None, str | None]:
    """The BDDL goal's first object and its target (``(On|In obj target)``; a one-argument predicate such as ``(Open
    drawer)``: that object and no target)."""
    for g in env.env.parsed_problem["goal_state"]:
        g = [str(x) for x in g]
        if len(g) >= 3:
            return g[1], (g[2] if g[0].lower() in ("on", "in") else None)
        if len(g) == 2:
            return g[1], None
    return None, None


def scene_entities(env):
    """The scene's entities (LIBERO's object states: objects and fixtures, sorted), each one's MuJoCo body ids, and
    the gripper's body ids."""
    sim = env.env.sim
    names = sorted(env.env.object_states_dict)
    nb = sim.model.nbody
    bname = [sim.model.body_id2name(i) or "" for i in range(nb)]
    bodies = [{i for i, b in enumerate(bname) if b == n or b.startswith(n + "_")} for n in names]
    grip = {i for i, b in enumerate(bname) if b.startswith("gripper0_")}
    return names, bodies, grip


def scene_positions(env, names) -> np.ndarray:
    """[K, 3] positions (m, world) of the named entities (NaN where LIBERO has none)."""
    osd = env.env.object_states_dict
    out = np.full((len(names), 3), np.nan, np.float32)
    for i, n in enumerate(names):
        try:
            out[i] = np.asarray(osd[n].get_geom_state()["pos"], np.float32)
        except (KeyError, AttributeError, TypeError):
            pass
    return out


def gripper_contacts(env, bodies, grip) -> np.ndarray:
    """[K] bool: whether any MuJoCo contact joins one of the gripper's bodies with entity k's."""
    sim = env.env.sim
    m, d = sim.model, sim.data
    out = np.zeros(len(bodies), bool)
    for i in range(int(d.ncon)):
        c = d.contact[i]
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        other = b2 if b1 in grip else b1 if b2 in grip else None
        if other is not None:
            for k, bs in enumerate(bodies):
                if other in bs:
                    out[k] = True
    return out


def budget(suite: str) -> int:
    return SUITE_STEPS.get("_".join(suite.split("_")[:2]), 400)


# ----------------------------------------------------------------------------- the simulator workers
class _Slot:
    def __init__(self, key, text, mover):
        self.key, self.text, self.mover = key, text, mover
        self.state = self.obs = None
        self.steps, self.moved, self.success, self.waypoints, self.wp = 0, np.zeros(3), False, [], 0
        self.goals, self.d0 = [], None
        self.facts, self.all_goals, self.z0 = False, False, {}   # start-state options "facts" / "all_goals"
        self.trace = None                                 # recorded steps (start state "record": true)


class _Worker:
    """Owns the LIBERO envs of one process and the slots assigned to it."""

    def __init__(self, cfg: dict):
        from vlmrl.flexpi.runtime import FlexPi, add_paths
        add_paths(cfg["repo"], cfg.get("libero_root"))
        self.cfg = cfg
        if cfg.get("wam"):                  # the native-chunk WAM executes the moves: inputs only here, no model
            from vlmrl.wam.native_wam import NativeWAMRuntime
            self.fp = NativeWAMRuntime(None, horizon=cfg["wam_horizon"], size=cfg["wam_size"])
        else:
            self.fp = FlexPi(cfg["repo"], cfg["ckpt"], intrinsics=cfg["intrinsics"], load_model=False, device="cpu",
                             libero_root=cfg.get("libero_root"))
        self.envs: collections.OrderedDict = collections.OrderedDict()       # key -> (env, text, inits)
        self.slots: dict[int, _Slot] = {}
        self.gens: dict = {}
        self._demos: dict = {}

    # -- envs
    def env(self, key):
        """The task's env (built, or the least recently used one evicted, as needed), its GL context made current."""
        from vlmrl.flexpi.libero_sim import close_env, libero_task, make_current
        if key in self.envs:
            self.envs.move_to_end(key)
        else:
            while len(self.envs) >= self.cfg["envs_per_worker"]:
                close_env(self.envs.popitem(last=False)[1][0])          # no other reference may outlive the close
            self.envs[key] = libero_task(key[0], key[1], self.cfg.get("seed", 0), hard_reset=False,
                                         domain=self.cfg.get("domain"))
        make_current(self.envs[key][0])
        return self.envs[key]

    def activate(self, s: _Slot):
        from vlmrl.flexpi.libero_sim import restore
        env = self.env(s.key)[0]
        s.mover.env = env
        if s.state is not None:
            restore(env, s.state)
        return env

    def demo(self, key, k):
        if key not in self._demos:
            import h5py
            from libero.libero import benchmark
            base = "_".join(key[0].split("_")[:2])
            name = benchmark.get_benchmark_dict()[key[0]]().get_task(key[1]).name
            with h5py.File(os.path.join(self.cfg["hdf5_dir"], base, f"{name}_demo.hdf5")) as f:
                ks = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))
                self._demos[key] = [(f["data"][d]["states"][:], f["data"][d]["obs/ee_pos"][:],
                                     f["data"][d]["actions"][:, 6]) for d in ks]
        d = self._demos[key]
        return d[k % len(d)]

    # -- observations
    def _goal_state(self, env, s: _Slot):
        from vlmrl.flexpi.libero_sim import entity_pos
        return [(entity_pos(env, o), entity_pos(env, t)) for o, t in s.goals]

    def obs(self, sid) -> dict:
        from vlmrl.flexpi.libero_sim import eef
        s = self.slots[sid]
        o = s.obs
        env = self.env(s.key)[0]
        p = eef(o)
        if s.all_goals:                                   # every goal entity, also a drawer's region or the stove
            from vlmrl.flexpi.facts import goal_entity_positions
            objs = entity_objects(goal_entity_positions(env), p)
        else:
            objs = goal_objects(zip(s.goals, self._goal_state(env, s)), p)
        state = np.r_[p * 100.0, float(np.clip(o["robot0_gripper_qpos"][0] / 0.04, 0, 1))].astype(np.float32)
        extras = {"moved": s.moved.astype(np.float32), "grip": s.mover.grip, "instruction": s.text,
                  "steps": s.steps, "objects": objs}
        if s.facts:                                       # exact scene facts for mid-training labels (never shown)
            from vlmrl.flexpi.facts import scene_facts
            extras["facts"] = scene_facts(env, o, s.z0)
        return {"image": vlm_image(o, self.cfg.get("image_size", 256)), "state": state, "extras": extras}

    def progress(self, s: _Slot, env) -> float:
        d = np.array([np.linalg.norm(o - t) for o, t in self._goal_state(env, s)])
        if not len(d):
            return 0.0
        return float(np.mean(np.clip(1.0 - d / np.maximum(s.d0, 1e-3), 0.0, 1.0)))

    # -- commands
    def reset(self, items):
        from vlmrl.flexpi.libero_sim import (Mover, goal_positions, pick_place_goals, restore, retarget, settle,
                                             snapshot, waypoints)
        out = []
        for sid, st in items:
            want = st.get("domain") or "S"
            assert want == (self.cfg.get("domain") or "S"), f"a start for domain {want} on a {self.cfg.get('domain') or 'S'} server"
            key = (st["suite"], int(st["task_id"]))
            env, text, inits = self.env(key)
            c = self.cfg
            mover = Mover(env, text, st.get("controller") or c["method"], self.fp, replan=c["replan"],
                          max_steps=c["max_steps"], radius=c["radius"])
            s = _Slot(key, text, mover)
            env.reset()
            if st.get("demo") is not None:
                states, ee, g = self.demo(key, int(st["demo"]))
                t = min(int(st.get("t", 0)), len(states) - 1)
                if t == 0:
                    s.obs = settle(env, env.set_init_state(states[0]), 10)
                else:                                     # a recorded state mid-demonstration, fingers as commanded
                    s.obs = restore(env, states[t], grip=float(g[t - 1]))
                    mover.grip = 1.0 if g[t - 1] > 0 else -1.0
                s.waypoints = [(p, q) for p, q, i in waypoints(ee, g, index=True) if i > t]
            else:
                s.obs = settle(env, env.set_init_state(inits[int(st.get("init", 0)) % len(inits)]), 30)
                if st.get("expert_demo") is not None:
                    states, ee, g = self.demo(key, int(st["expert_demo"]))
                    s0 = states[0]
                    here = goal_positions(env)
                    state = env.get_sim_state()
                    env.set_init_state(s0)
                    there = goal_positions(env)
                    s.obs = env.set_init_state(state)
                    s.waypoints = retarget(waypoints(ee, g), there, here)
            s.goals = pick_place_goals(env)
            s.d0 = np.array([np.linalg.norm(o - t) for o, t in self._goal_state(env, s)])
            s.facts, s.all_goals = bool(st.get("facts")), bool(st.get("all_goals"))
            if s.facts:
                from vlmrl.flexpi.facts import initial_heights
                s.z0 = initial_heights(env)
            s.state = snapshot(env)
            if st.get("record"):
                self._start_trace(s, st)
            self.slots[sid] = s
            out.append((sid, self.obs(sid)))
        return out

    # -- recording (data for fine-tuning Flex-π as a world model)
    def _start_trace(self, s: _Slot, st: dict):
        """Record every executed step's action and state, and every ``frame_stride``-th step's frames and depth in
        the dataset's orientation (LIBERO's renders rotated 180 degrees), from the initial observation on. Every step
        also records every scene entity's position (``scene_pos`` [K, 3] m, entities ``scene_names``: LIBERO's object
        states, objects and fixtures) and which of them the gripper touches (``contact`` [K], from MuJoCo's contacts
        between the gripper's bodies and the entity's); the BDDL goal's first object and its target are
        ``goal_names``."""
        env = s.mover.env
        names, bodies, grip_bodies = scene_entities(env)
        s.trace = {"start": dict(st), "instruction": s.text, "action": [], "state": [], "frame_t": [], "agentview": [],
                   "wrist": [], "depth_agentview": [], "depth_wrist": [], "success": [], "scene_names": list(names),
                   "goal_names": [n or "" for n in goal_names(env)], "scene_pos0": scene_positions(env, names),
                   "movable_names": sorted(getattr(env.env, "objects_dict", {}) or {}),
                   "scene_pos": [], "contact": []}
        stride = self.cfg.get("frame_stride", 4)
        self._record_frame(s, s.obs, env)
        orig = s.mover._step

        def step(a, s=s, orig=orig):
            obs = orig(a)
            e = s.mover.env
            s.trace["action"].append(np.asarray(a, np.float32))
            s.trace["success"].append(bool(s.mover.success))
            s.trace["scene_pos"].append(scene_positions(e, names))
            s.trace["contact"].append(gripper_contacts(e, bodies, grip_bodies))
            if len(s.trace["action"]) % stride == 0:
                self._record_frame(s, obs, e)
            return obs

        s.mover._step = step

    def _record_frame(self, s: _Slot, obs, env):
        from experiments.libero.libero_utils import get_libero_image, get_libero_per_cam_depth_uint16_mm, quat2axisangle

        from vlmrl.flexpi.runtime import clip_depth
        img, dep = get_libero_image(obs), get_libero_per_cam_depth_uint16_mm(clip_depth(obs), env)
        tr = s.trace
        tr["frame_t"].append(len(tr["action"]))
        tr["agentview"].append(img["image"])
        tr["wrist"].append(img["wrist_image"])
        tr["depth_agentview"].append(dep["image"])
        tr["depth_wrist"].append(dep["wrist_image"])
        tr["state"].append(np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                           obs["robot0_gripper_qpos"]]).astype(np.float32))

    def trace(self, sids):
        """The recorded traces of these slots (and forget them)."""
        out = []
        for sid in sids:
            s = self.slots[sid]
            tr, s.trace = s.trace, None
            if tr is not None:
                tr = {k: (np.stack(v) if isinstance(v, list) and v and isinstance(v[0], np.ndarray) else v)
                      for k, v in tr.items()}
                tr["scene_names"] = np.array(tr.get("scene_names", []), dtype=str)
                tr["goal_names"] = np.array(tr.get("goal_names", []), dtype=str)
                tr["movable_names"] = np.array(tr.get("movable_names", []), dtype=str)
            out.append((sid, tr))
        return out

    def _advance(self, sid, value):
        from vlmrl.flexpi.libero_sim import eef, snapshot
        s = self.slots[sid]
        env = self.activate(s)
        try:
            req = self.gens[sid].send(value)
            s.state = snapshot(env)
            return [("req", sid, (*req, s.mover.method))]
        except StopIteration as e:
            r = e.value
            del self.gens[sid]
            s.moved = VLM_TO_WORLD.T @ (eef(r.obs) - s.start) * 100.0
            s.obs, s.steps, s.success = r.obs, s.steps + r.steps, s.mover.success
            s.state = snapshot(env)
            done = s.success or s.steps >= budget(s.key[0])
            info = {"success": bool(s.success), "steps": s.steps, "goal_progress": self.progress(s, env)}
            return [("done", sid, {"obs": self.obs(sid), "reward": float(s.success), "terminated": bool(done),
                                   "info": info})]
        except Exception as e:                    # one slot's failure ends its episode, not the whole step
            import traceback
            traceback.print_exc()
            self.gens.pop(sid, None)
            return [("done", sid, {"obs": self.obs(sid), "reward": 0.0, "terminated": True,
                                   "info": {"success": False, "steps": s.steps, "goal_progress": 0.0,
                                            "error": repr(e)}})]

    def move(self, items):
        from vlmrl.flexpi.libero_sim import eef
        out = []
        for sid, a in items:
            s = self.slots[sid]
            self.activate(s)
            a = np.asarray(a, np.float64)
            move = np.clip(a[:3], -self.cfg["max_delta"], self.cfg["max_delta"]) / 100.0
            grip = None if abs(a[3]) < 1e-6 else (1.0 if a[3] < 0 else -1.0)       # VLM: < 0 close; LIBERO: +1 close
            s.start = eef(s.obs)
            self.gens[sid] = s.mover.move_gen(s.obs, s.start + VLM_TO_WORLD @ move, grip)
            out += self._advance(sid, None)
        return out

    def chunks(self, items):
        out = []
        for sid, chunk in items:
            out += self._advance(sid, chunk)
        return out

    def expert(self, sids):
        """The move (VLM frame, cm, grip) to each slot's demonstration waypoints in turn; a waypoint the last move did
        not reach (farther than 1.5 cm, or the trust radius + 0.5 cm, e.g. a move clipped to ``max_delta``) is
        issued again."""
        from vlmrl.flexpi.libero_sim import eef
        out = []
        for sid in sids:
            s = self.slots[sid]
            if not s.waypoints:
                out.append((sid, np.zeros(4)))
                continue
            p = eef(s.obs)
            tol = self.cfg["radius"] + 0.005 if s.mover.method == "trust" else 0.015
            last = s.waypoints[s.wp - 1] if s.wp > 0 else None
            if last is not None and (np.linalg.norm(last[0] - p) > tol or last[1] != s.mover.grip):
                target, g = last
            else:
                target, g = s.waypoints[min(s.wp, len(s.waypoints) - 1)]
                s.wp = min(s.wp + 1, len(s.waypoints))
            out.append((sid, np.r_[VLM_TO_WORLD.T @ (np.asarray(target) - p) * 100.0, -1.0 if g > 0 else 1.0]))
        return out

    def plan(self, items):
        """``demo_plan`` of demonstrations ``(suite, task_id, k)``: ``{"t": turn start steps, "t_next": where each
        turn ends, "moves": [n, 4] the expert's moves (VLM frame cm, grip < 0 close), "T": the demonstration's
        length}``."""
        from vlmrl.flexpi.libero_sim import demo_plan
        out = []
        for suite, tid, k in items:
            _, ee, g = self.demo((suite, int(tid)), int(k))
            pl = demo_plan(ee, g)
            moves = np.array([np.r_[VLM_TO_WORLD.T @ d * 100.0, -1.0 if q > 0 else 1.0] for _, d, q, _ in pl])
            out.append({"t": [p[0] for p in pl], "t_next": [p[3] for p in pl], "moves": moves.reshape(-1, 4),
                        "T": len(ee)})
        return out

    def drop(self, sids):
        for sid in sids:
            self.slots.pop(sid, None)
            self.gens.pop(sid, None)
        return []


def _more_files():
    """Raise the open-file limit to the hard limit: torch passes the tensors in chunk requests between processes as
    file descriptors, and hundreds of slots in flight exceed the usual 1024."""
    import resource
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, min(hard, 65536)), hard))


def _worker_main(conn, cfg):
    import traceback
    _more_files()
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):    # many workers share the cores
        os.environ[k] = str(cfg.get("threads", 2))
    if cfg.get("render_gpu") is not None:            # the GPU this worker's MuJoCo renderers live on (EGL)
        os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["MUJOCO_EGL_DEVICE_ID"] = str(cfg["render_gpu"])
    import torch
    torch.set_num_threads(cfg.get("threads", 2))
    w = _Worker(cfg)
    conn.send(("ready", os.getpid()))
    while True:
        cmd, payload = conn.recv()
        if cmd == "close":
            break
        try:
            conn.send(("ok", getattr(w, cmd)(payload)))
        except Exception as e:                           # report instead of hanging the server
            traceback.print_exc()
            conn.send(("error", repr(e)))


# ----------------------------------------------------------------------------- the server
class LiberoServer:
    def __init__(self, fp, cfg: dict, workers: int = 16, max_batch: int = 16, gather: float = 0.3,
                 render_gpus: list | None = None, reserve: dict | None = None):
        """``render_gpus``: the GPU each worker renders on (cycled; default: this process's). ``reserve``: workers
        set aside for a group, ``{group: n}`` (the last n workers serve only that group, the rest every other group),
        so two clients' requests (served concurrently) never share a worker; Flex-π's forwards take turns."""
        import multiprocessing as mp
        import threading
        self.fp, self.cfg, self.max_batch, self.gather = fp, cfg, max_batch, gather
        self.gpu, self.state_lock = threading.Lock(), threading.RLock()
        self.pools: dict[str, list[int]] = {}
        free = list(range(workers))
        for g, n in (reserve or {}).items():
            self.pools[g], free = free[len(free) - n:], free[:len(free) - n]
        self.default_pool = free
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for i in range(workers):
            a, b = ctx.Pipe()
            wcfg = {**cfg, "render_gpu": render_gpus[i % len(render_gpus)] if render_gpus else None}
            p = ctx.Process(target=_worker_main, args=(b, wcfg), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        for c in self.conns:
            assert c.recv()[0] == "ready"
        self.sessions: dict[str, list[int]] = {}
        self.groups: dict[str, str] = {}                 # session -> group
        self.owner: dict[int, int] = {}                  # slot id -> worker
        self.keys: dict[int, tuple] = {}                 # slot id -> (suite, task)
        self.next_sid = 0
        self.timing = collections.Counter()

    # -- helpers
    def _reply(self, w):
        tag, val = self.conns[w].recv()
        if tag != "ok":
            raise RuntimeError(f"worker {w}: {val}")
        return val

    def _scatter(self, cmd, by_worker: dict):
        for w, payload in by_worker.items():
            self.conns[w].send((cmd, payload))
        return {w: self._reply(w) for w in by_worker}

    def _assign(self, key, live: collections.Counter, tasks: dict, pool: list) -> int:
        """The worker (of ``pool``) for a new slot: the least loaded among those already serving its task or with
        room for one more task's env (``envs_per_worker``), so no worker swaps envs in and out."""
        cap = self.cfg["envs_per_worker"]
        avg = (sum(live[w] for w in pool) + 1) / len(pool)
        serving = [w for w in pool if key in tasks[w] and live[w] < avg + 2]
        room = [w for w in pool if len(tasks[w]) < cap]
        cand = serving + [w for w in room if live[w] < avg + 1] or room or list(pool)
        w = min(cand, key=lambda w: (live[w], key not in tasks[w]))
        live[w] += 1
        tasks[w].add(key)
        return w

    def _sids(self, msg):
        with self.state_lock:
            ss = self.sessions[msg.get("session", "default")]
            return [ss[int(i)] for i in msg["ids"]]

    # -- routes
    def env_reset(self, msg):
        """New slots for a session. A reset also ends the other sessions of its ``group`` (one rollout at a time per
        client: the trainer's training rollouts and its evaluation alternate), so their envs are free for these;
        other groups (e.g. a data collection) keep theirs."""
        with self.state_lock:
            return self._reset(msg)

    def _reset(self, msg):
        t0 = time.time()
        session, group = msg.get("session", "default"), msg.get("group", "default")
        drops = collections.defaultdict(list)
        for sess in [x for x, g in self.groups.items() if g == group]:
            for s in self.sessions.pop(sess, []):
                drops[self.owner.pop(s)].append(s)
                self.keys.pop(s)
            self.groups.pop(sess)
        self._scatter("drop", drops)
        self.groups[session] = group
        live, tasks = collections.Counter(), collections.defaultdict(set)
        for ss in self.sessions.values():                 # other groups' slots still hold their workers
            for s in ss:
                live[self.owner[s]] += 1
                tasks[self.owner[s]].add(self.keys[s])
        sids, items = [], collections.defaultdict(list)
        for st in msg["start_states"]:
            sid, key = self.next_sid, (st["suite"], int(st["task_id"]))
            self.next_sid += 1
            w = self._assign(key, live, tasks, self.pools.get(group, self.default_pool))
            self.owner[sid], self.keys[sid] = w, key
            self.sessions.setdefault(session, []).append(sid)
            sids.append(sid)
            items[w].append((sid, st))
        obs = {sid: o for rep in self._scatter("reset", items).values() for sid, o in rep}
        self.timing["reset_sec"] += time.time() - t0
        return {"obs": [obs[s] for s in sids]}

    def env_step(self, msg):
        from vlmrl.flexpi.steer import Steer
        t0 = time.time()
        sids = self._sids(msg)
        items = collections.defaultdict(list)
        for sid, a in zip(sids, np.asarray(msg["actions"], np.float64)):
            items[self.owner[sid]].append((sid, a))
        for w, payload in items.items():
            self.conns[w].send(("move", payload))
        outstanding = collections.Counter({w: 1 for w in items})
        reqs, done = collections.deque(), {}
        while len(done) < len(sids):
            # collect worker replies until a full batch is queued, or `gather` seconds after the first request (larger
            # batches use the GPU better), or nothing is outstanding
            deadline = time.time() + self.gather if reqs else None
            while len(reqs) < self.max_batch:
                pending = [self.conns[w] for w in outstanding if outstanding[w]]
                if not pending:
                    break
                ready = wait(pending, timeout=None if deadline is None else max(0.0, deadline - time.time()))
                if not ready:
                    break
                for c in ready:
                    w = self.conns.index(c)
                    outstanding[w] -= 1
                    for kind, sid, val in self._reply(w):
                        if kind == "req":
                            reqs.append((sid, val))
                        else:
                            done[sid] = val
                if reqs and deadline is None:
                    deadline = time.time() + self.gather
                if not reqs and len(done) == len(sids):
                    break
            if not reqs and not any(outstanding.values()) and len(done) < len(sids):
                raise RuntimeError(f"lost slots: {sorted(set(sids) - set(done))}")
            if reqs:
                method = reqs[0][1][5]
                batch = []
                while reqs and len(batch) < self.max_batch and reqs[0][1][5] == method:
                    batch.append(reqs.popleft())
                r = [v for _, v in batch]
                steer = None if method in ("policy", "wampolicy") else Steer(
                    disp=np.stack([x[2] for x in r]), n=np.array([x[3] for x in r]), grip=np.array([x[4] for x in r]),
                    method=method, seg=self.cfg["replan"], radius=self.cfg["radius"])
                tc = time.time()
                with self.gpu:
                    chunks = self.fp.chunks([x[0] for x in r], [x[1] for x in r], steer, max_batch=self.max_batch)
                self.timing["chunk_sec"] += time.time() - tc
                self.timing["chunks"] += len(batch)
                back = collections.defaultdict(list)
                for (sid, _), ch in zip(batch, chunks):
                    back[self.owner[sid]].append((sid, ch))
                for w, payload in back.items():
                    self.conns[w].send(("chunks", payload))
                    outstanding[w] += 1
        self.timing["moves"] += len(sids)
        self.timing["step_sec"] += time.time() - t0
        return {"results": [done[s] for s in sids]}

    def env_expert(self, msg):
        sids = self._sids(msg)
        items = collections.defaultdict(list)
        for sid in sids:
            items[self.owner[sid]].append(sid)
        moves = {sid: m for rep in self._scatter("expert", items).values() for sid, m in rep}
        return {"actions": np.stack([moves[s] for s in sids])}

    def env_demo_plan(self, msg):
        """The waypoint expert's turn plan along recorded demonstrations (``msg["demos"]``: ``[suite, task_id, k]``),
        spread over the workers."""
        demos = [tuple(d) for d in msg["demos"]]
        items = collections.defaultdict(list)
        for i, d in enumerate(demos):
            items[i % len(self.conns)].append(d)
        it = {w: iter(r) for w, r in self._scatter("plan", items).items()}
        return {"plans": [next(it[i % len(self.conns)]) for i in range(len(demos))]}

    def env_trace(self, msg):
        """The recorded steps of slots reset with ``"record": true`` (see ``_Worker._start_trace``)."""
        sids = self._sids(msg)
        items = collections.defaultdict(list)
        for sid in sids:
            items[self.owner[sid]].append(sid)
        tr = {sid: t for rep in self._scatter("trace", items).values() for sid, t in rep}
        return {"traces": [tr[s] for s in sids]}

    def tasks(self, msg):
        """Instructions of ``(suite, task_id)`` tasks, keyed ``"suite:task_id"``."""
        from vlmrl.flexpi.libero_sim import task_instruction
        return {"instructions": {f"{s}:{t}": task_instruction(s, int(t)) for s, t in msg["tasks"]}}

    def info(self, msg):
        t = dict(self.timing)
        if t.get("chunks"):
            t["sec_per_chunk"] = t["chunk_sec"] / t["chunks"]
        if t.get("moves"):
            t["sec_per_move"] = t["step_sec"] / t["moves"]
        return {"cfg": {k: v for k, v in self.cfg.items() if k not in ("repo", "ckpt", "intrinsics", "libero_root",
                                                                       "hdf5_dir")},
                "timing": t, "slots": len(self.owner), "sessions": len(self.sessions)}

    def close(self):
        for c in self.conns:
            c.send(("close", None))


def main():
    _more_files()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--intrinsics", required=True)
    p.add_argument("--libero-root", default=None, help="a LIBERO tree (LIBERO-PRO: its perturbed suites too)")
    p.add_argument("--hdf5-dir", default=None)
    p.add_argument("--method", default="trust", help="trust | project | sdedit_project | guide | straight | policy")
    p.add_argument("--radius", type=float, default=0.03, help="trust region (m)")
    p.add_argument("--replan", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=64, help="simulator steps per move")
    p.add_argument("--max-delta", type=float, default=15.0, help="cm per move")
    p.add_argument("--steps", type=int, default=4, help="denoising steps")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--envs-per-worker", type=int, default=2)
    p.add_argument("--max-batch", type=int, default=16)
    p.add_argument("--gather", type=float, default=0.3, help="seconds to wait for a fuller chunk batch")
    p.add_argument("--render-gpus", default=None, help="comma-separated GPUs for the workers' renderers (cycled)")
    p.add_argument("--reserve", default=None, help="workers set aside for a client group, e.g. collect:8")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--wam", default=None, help="a native-chunk WAM checkpoint executing the moves (--method wam, "
                                               "wam2d or wampolicy) instead of Flex-π")
    p.add_argument("--wam-steps", type=int, default=10, help="the WAM policy's denoising steps")
    p.add_argument("--wam-trust-base", default="none", help="wamtrust / wamproject: the policy projected (none / 3d)")
    p.add_argument("--wam-guidance", type=float, default=1.0)
    p.add_argument("--domain", default=None, help="render in a visual domain (vlmrl.flexpi.domain: R); default S")
    a = p.parse_args()
    from vlmrl.envs.remote import serve
    from vlmrl.flexpi.runtime import FlexPi, add_paths, limit_memory
    limit_memory()
    if a.wam:
        from vlmrl.wam.native_wam import NativeWAMRuntime
        add_paths(a.repo, a.libero_root)
        fp = NativeWAMRuntime(a.wam, policy_steps=a.wam_steps, trust_base=a.wam_trust_base, guidance=a.wam_guidance)
    else:
        fp = FlexPi(a.repo, a.ckpt, intrinsics=a.intrinsics, steps=a.steps, libero_root=a.libero_root,
                    load_model=a.method != "straight")
    cfg = {"repo": a.repo, "ckpt": a.ckpt, "intrinsics": a.intrinsics, "libero_root": a.libero_root,
           "hdf5_dir": a.hdf5_dir, "method": a.method, "radius": a.radius, "replan": a.replan,
           "max_steps": a.max_steps, "max_delta": a.max_delta, "envs_per_worker": a.envs_per_worker,
           "domain": a.domain, "wam": a.wam, "wam_horizon": getattr(fp, "horizon", None), "wam_size": getattr(getattr(fp, "wam", None),
                                                                                        "size", None)}
    gpus = [int(g) for g in a.render_gpus.split(",")] if a.render_gpus else None
    reserve = {g: int(n) for g, n in (x.split(":") for x in a.reserve.split(","))} if a.reserve else None
    srv = LiberoServer(fp, cfg, a.workers, a.max_batch, a.gather, gpus, reserve)
    serve({"/env/reset": srv.env_reset, "/env/step": srv.env_step, "/env/expert": srv.env_expert,
           "/env/demo_plan": srv.env_demo_plan,
           "/env/trace": srv.env_trace, "/tasks": srv.tasks, "/info": srv.info}, a.port, threaded=bool(reserve))


if __name__ == "__main__":
    main()
