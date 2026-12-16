"""Flex-π fine-tuned as an action-conditioned world model (``scripts/flexpi_wm_train.py``), behind ``RemoteWAM``'s
protocol, for one-step offline VLM-RL on LIBERO (``env=libero_wam``). Runs in Flex-π's environment:

    python -m vlmrl.flexpi.wam --repo <flex-pi> --ckpt <step_N.pt> --intrinsics <json> --adapter wm_lora.pt \\
        --starts data/libero_starts --port 8780

An episode is one move. It starts from a recorded demonstration state (``scripts/flexpi_starts.py``: ``{"task":
"suite:id", "index": i}``); the VLM's move ``(dx, dy, dz cm, grip)`` in ``vlmrl.envs.libero``'s frame becomes one
Flex-π action chunk steered onto it (``trust``), and the fine-tuned model imagines the 32 steps given that chunk once
(long imagined horizons compound errors); the frame at the move's end (stride 4) is the outcome. A grip change follows
as in the simulator: a second, stationary chunk with the new grip (``GRIP_STEPS``), imagined from the first's outcome
(its views cut from the imagined composite, depth from the imagined pointmap, the hand dead-reckoned with ``GAIN``).

``--cond`` (a command-conditioned model, ``vlmrl.flexpi.cond``, ``scripts/flexpi_cond_train.py``): each move is one
imagined window conditioned on the command itself (the displacement, its pace and the gripper), the model's prediction
of what the deployed controller (``trust`` steering, closed loop) does with it, grip change included; no chunk and no
open-loop correction. Episodes may then run several moves (``env_kwargs.wam_max_turns``): the hand is dead-reckoned to
the command (``trust`` ends within its radius), and the goal objects too (``Entities``: an object the gripper closes
on within ``GRASP`` of the hand moves with it until it opens), so the VLM keeps its object lines and ``progress`` (the
simulator's ``goal_progress``) is defined.

The outcome's scores (``extras``), against the same demonstration: ``demo_sim`` / ``demo_patch``, the DINOv3 cosine
similarity of the outcome's agentview and wrist features to the demonstration's state where the waypoint expert's move
from the start ends (mean-pooled / per patch, averaged); ``goal_sim``, the same to the demonstration's final frame (a
success); ``neg_depth_err``, minus the mean agentview depth difference (m) to that reference state; ``value``, a learned
estimate of how close the outcome is to finishing the task (``scripts/flexpi_value.py``: the long-horizon term, since a
move's immediate progress does not pay for closing the gripper). The expert's move itself is the start state's
``ref_action`` (``action_align``, no imagination needed).
"""
from __future__ import annotations

import argparse
import itertools
import os

import numpy as np
import torch

from vlmrl.flexpi.server import VLM_TO_WORLD
from vlmrl.flexpi.steer import GAIN, Steer, steps_for

OPEN, CLOSED = 0.039, 0.010            # finger joint position (m) of an open / closed Panda gripper
GRIP_STEPS = 12                        # steps to close or open the fingers in place (the simulator's 10, stride 4)
OPEN_LOOP = 1.85                       # one open-loop chunk overshoots a move (median 1.52x; 1.16x at 1.5)
SCORES = ("demo_sim", "demo_patch", "goal_sim", "neg_depth_err", "value")


def _resize(img: np.ndarray, size: int, nearest: bool = False) -> np.ndarray:
    from PIL import Image
    im = Image.fromarray(img)
    return np.asarray(im.resize((size, size), Image.NEAREST if nearest else Image.BILINEAR))


def obs_of(d: dict, i: int, prefix: str = "") -> dict:
    """Observation ``i`` of a start-state file (``prefix``: ``"ref_"`` its reference state, ``"final_"`` a final one)."""
    return {"agent": d[prefix + "agent"][i], "wrist": d[prefix + "wrist"][i], "depth_a": d[prefix + "depth_a"][i],
            "depth_w": d[prefix + "depth_w"][i], "state": d[prefix + "state"][i]}


GRASP = 0.05                           # m: an object within this of the hand when the gripper closes is held


class Entities:
    """The goal objects and their targets of one imagined episode, dead-reckoned: positions (world, m) from the start
    state; an object the gripper closes on (the nearest within ``GRASP`` of the hand) moves with the hand until the
    gripper opens. ``goals``: (object index, target index) pairs."""

    def __init__(self, names: list[str], pos: np.ndarray, goals: list[tuple[int, int]]):
        self.names, self.pos, self.goals = list(names), np.asarray(pos, np.float64).copy(), list(goals)
        self.held: int | None = None
        self.rest_z = 0.0
        self.d0 = np.array([np.linalg.norm(self.pos[o] - self.pos[t]) for o, t in self.goals])

    @classmethod
    def from_start(cls, objects: list[dict], hand: np.ndarray, goal_pos: np.ndarray | None = None) -> "Entities":
        """From the start state's object lines (name + offset from the hand, cm, move frame). ``goal_pos``: the BDDL
        goal's positions [object, target, object, target, ...] (``flexpi_starts.py``), which say which line is which;
        without them the lines are taken as object, target, object, target."""
        pos = np.array([hand + VLM_TO_WORLD @ (np.asarray(o["offset"], np.float64) / 100.0) for o in objects])
        names = [o["name"] for o in objects]
        if goal_pos is not None and len(pos):
            g = np.asarray(goal_pos, np.float64).reshape(-1, 3)
            near = lambda q: int(np.argmin(np.linalg.norm(pos - q, axis=1)))
            goals = [(near(g[2 * i]), near(g[2 * i + 1])) for i in range(len(g) // 2)]
        else:
            goals = [(2 * i, 2 * i + 1) for i in range(len(names) // 2)]
        return cls(names, pos, goals)

    def objects(self) -> set[int]:
        return {o for o, _ in self.goals}

    def update(self, hand_before: np.ndarray, hand_after: np.ndarray, closed_before: bool, closed_after: bool):
        """A move: the hand from ``hand_before`` to ``hand_after``, then the gripper set (closed or not before and
        after), as the controller executes a move. A released object comes to rest on a target below it (within
        ``GRASP`` horizontally) or back at the height it was picked up from."""
        if self.held is not None:
            self.pos[self.held] += hand_after - hand_before
        if closed_after and not closed_before and self.held is None:
            cand = [i for i in self.objects() if np.linalg.norm(self.pos[i] - hand_after) < GRASP]
            if cand:
                self.held = min(cand, key=lambda i: np.linalg.norm(self.pos[i] - hand_after))
                self.rest_z = float(self.pos[self.held][2])
        if not closed_after and self.held is not None:
            p = self.pos[self.held]
            below = [t for _, t in self.goals if np.linalg.norm(self.pos[t][:2] - p[:2]) < GRASP]
            p[2] = self.pos[below[0]][2] if below else self.rest_z
            self.held = None

    def lines(self, hand: np.ndarray) -> list[dict]:
        """The VLM's object lines (``vlmrl.flexpi.server.goal_objects``' format) relative to ``hand``."""
        return [{"name": n, "offset": (VLM_TO_WORLD.T @ (p - hand) * 100.0).astype(np.float32)}
                for n, p in zip(self.names, self.pos)]

    def progress(self) -> float:
        """How much of the goal objects' initial distance to their targets has been closed (mean, clipped)."""
        if not self.goals:
            return 0.0
        d = np.array([np.linalg.norm(self.pos[o] - self.pos[t]) for o, t in self.goals])
        return float(np.mean(np.clip(1.0 - d / np.maximum(self.d0, 1e-3), 0.0, 1.0)))


class ImaginedLibero:
    def __init__(self, fp, starts_dir: str, max_delta: float = 15.0, image_size: int = 256, radius: float = 0.03,
                 batch: int = 16, value: str | None = None, cond: bool = False, cfg: float = 1.0, steps: int = 8):
        """``batch``: moves imagined together (a ``wam_step`` of any size is split). ``value``: a value head
        (``scripts/flexpi_value.py``) for the ``value`` score (0 without). ``cond``: ``fp`` is command-conditioned
        (``cond.load``); ``cfg``: its classifier-free guidance weight; ``steps``: denoising steps per imagined move."""
        self.fp, self.dir, self.max_delta, self.size, self.radius = fp, starts_dir, max_delta, image_size, radius
        self.batch, self.cond, self.cfg, self.steps = batch, cond, cfg, steps
        self.value = None
        if value:
            import importlib.util
            spec = importlib.util.spec_from_file_location("flexpi_value", os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "scripts", "flexpi_value.py"))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self.value = mod.load(value, fp.device)
        self.slots: dict[int, dict] = {}
        self._ids = itertools.count()
        self._epoch = 0                    # wam_init calls so far: slots of older ones are dropped
        self._tasks: dict = {}
        self._feat: dict = {}

    # ------------------------------------------------------------------ data
    def task(self, name: str) -> dict:
        """A task's start-state file (``<suite>_<id>.npz``), loaded once."""
        if name not in self._tasks:
            with np.load(os.path.join(self.dir, name.replace(":", "_") + ".npz")) as d:
                self._tasks[name] = {k: d[k] for k in d.files}
        return self._tasks[name]

    def _inputs(self, s):
        return self.fp.inputs_from_frames(s["agent"], s["wrist"], s["state"], s["depth_a"], s["depth_w"])

    @torch.no_grad()
    def dino(self, obs: list[dict]) -> torch.Tensor:
        """Per-patch DINOv3 features of observations' agentview and wrist cameras, unit length [B, P, D]."""
        m = self.fp.model
        inputs = [self._inputs(o) for o in obs]
        per_cam = {k: torch.cat([i["per_cam"][k] for i in inputs]).to(self.fp.device, torch.bfloat16).unsqueeze(2)
                   for k in inputs[0]["per_cam"]}
        f = m.dino_encoder.encode_video(video=None, per_cam=per_cam, concat_mode="robotwin", **m._dino_encode_kwargs(),
                                        first_frame_only=True)                   # [B, D, 1, P, 1]
        return torch.nn.functional.normalize(f[:, :, 0, :, 0].float().transpose(1, 2), dim=-1)

    def _ref(self, task: str, i: int) -> dict:
        """DINO features of a start state's reference state and of its demonstration's final frame."""
        key = (task, i)
        if key not in self._feat:
            d = self.task(task)
            f = self.dino([obs_of(d, i, "ref_"), obs_of(d, int(d["demo"][i]), "final_")])
            self._feat[key] = {"ref": f[0], "final": f[1]}
        return self._feat[key]

    def scores(self, outcomes: list[dict], tasks: list[str], idx: list[int]) -> dict[str, np.ndarray]:
        """``SCORES`` of outcome observations of the start states ``(tasks[j], idx[j])``."""
        f = self.dino(outcomes)
        refs = [self._ref(t, i) for t, i in zip(tasks, idx)]
        pooled = lambda x: torch.nn.functional.normalize(x.mean(-2), dim=-1)
        out = {k: [] for k in SCORES}
        with torch.no_grad():
            out["value"] = (self.value(f).float().cpu().tolist() if self.value is not None else [0.0] * len(outcomes))
        for j, r in enumerate(refs):
            out["demo_sim"].append(float(pooled(f[j]) @ pooled(r["ref"])))
            out["demo_patch"].append(float((f[j] * r["ref"]).sum(-1).mean()))
            out["goal_sim"].append(float(pooled(f[j]) @ pooled(r["final"])))
            ref_depth = self.task(tasks[j])["ref_depth_a"][idx[j]].astype(np.float32) / 1000.0
            dep = outcomes[j]["depth_a"].astype(np.float32) / 1000.0
            ok = (ref_depth < 1.5) & (dep < 1.5)
            out["neg_depth_err"].append(-float(np.abs(dep - ref_depth)[ok].mean()) if ok.any() else -1.5)
        return {k: np.array(v, np.float32) for k, v in out.items()}

    def vlm_frame(self, s) -> np.ndarray:
        return np.ascontiguousarray(s["agent"][:, ::-1])         # the dataset's orientation rotated back, upright

    # ------------------------------------------------------------------ slots
    def start(self, task: str, index: int, instruction: str, objects: list[dict] | None = None) -> int:
        d = self.task(task)
        sid = next(self._ids)
        s = {"task": task, "index": int(index), "instruction": str(instruction), "steps": 0, "epoch": self._epoch,
             **{k: (v.astype(np.float64).copy() if k == "state" else v) for k, v in obs_of(d, int(index)).items()}}
        s["grip"] = -1.0 if s["state"][6] > 0.02 else 1.0
        if objects is not None:
            s["entities"] = Entities.from_start(objects, s["state"][:3].copy(),
                                                d["goal_pos"][int(index)] if "goal_pos" in d else None)
        self.slots[sid] = s
        return sid

    @torch.no_grad()
    def advance(self, ids, chunks: np.ndarray, grip: np.ndarray, k: np.ndarray) -> None:
        """Imagine the 32 steps of each slot given its action chunk [n, 32, 7]; the imagined frame ``k`` (stride 4, the
        chunk's first ``4 k`` steps executed) becomes the slot's observation."""
        from vlmrl.flexpi.runtime import split_views
        ss = [self.slots[int(i)] for i in ids]
        out = self.fp.imagine([self._inputs(s) for s in ss], [self.fp.prompt(s["instruction"]) for s in ss],
                              given_action=chunks)
        k = np.minimum(np.asarray(k, int), out["frames"].shape[1] - 1)
        depth = self._pointmap_depth(out["latents"]["p"], k)
        for j, (s, ch) in enumerate(zip(ss, chunks)):
            views = split_views(out["frames"][j, k[j]])
            s["agent"], s["wrist"] = _resize(views["agentview"], self.size), _resize(views["wrist"], self.size)
            s["depth_a"] = _resize(depth[j]["agentview"], self.size, nearest=True)
            s["depth_w"] = _resize(depth[j]["wrist"], self.size, nearest=True)
            done = np.asarray(ch[:4 * k[j]], np.float64)
            moved = (done[:, :3] * GAIN).sum(0)
            s["state"][:3] += moved
            s["state"][3:6] += 0.5 * done[:, 3:6].sum(0)
            s["grip"] = float(grip[j])
            s["state"][6:8] = (CLOSED, -CLOSED) if grip[j] > 0 else (OPEN, -OPEN)
            s["moved"] = s.get("moved", 0.0) + VLM_TO_WORLD.T @ moved * 100.0
            s["steps"] += 4 * int(k[j])

    def chunks_for(self, ids, disp, n, grip) -> np.ndarray:
        """Trust-steered chunks from the slots' observations toward ``disp`` (m) over ``n`` steps with ``grip``."""
        ss = [self.slots[int(i)] for i in ids]
        steer = Steer(disp=disp, n=n, grip=grip, method="trust", seg=None, radius=self.radius)
        return self.fp.chunks([self._inputs(s) for s in ss], [self.fp.prompt(s["instruction"]) for s in ss], steer)

    def plan(self, ids, actions):
        """VLM moves -> (steered displacement m, steps, grip before, grip after) per slot. The displacement and its
        steps are divided by ``OPEN_LOOP``: one steered chunk executed open loop overshoots its displacement (a
        median 1.5x in the simulator: the linear gain model holds for the server's closed loop, which re-steers every
        8 steps), so the imagined chunk ends about where the simulator's execution of the move would."""
        ss = [self.slots[int(i)] for i in ids]
        acts = np.asarray(actions, np.float64).reshape(len(ids), -1)
        disp = np.stack([VLM_TO_WORLD @ np.clip(a[:3], -self.max_delta, self.max_delta) / 100.0 for a in acts])
        grip = np.array([s["grip"] if abs(a[3]) < 1e-6 else (1.0 if a[3] < 0 else -1.0) for s, a in zip(ss, acts)])
        n = np.minimum(steps_for(np.linalg.norm(disp, axis=1), horizon=self.fp.horizon), self.fp.horizon)
        n = np.minimum(np.maximum(np.round(n / OPEN_LOOP).astype(int), 4), n)
        return disp / OPEN_LOOP, n, np.array([s["grip"] for s in ss]), grip

    def _show(self, s: dict, frame: np.ndarray, depth: dict) -> None:
        """Make an imagined composite frame (and its pointmap depth) the slot's observation."""
        from vlmrl.flexpi.runtime import split_views
        views = split_views(frame)
        s["agent"], s["wrist"] = _resize(views["agentview"], self.size), _resize(views["wrist"], self.size)
        s["depth_a"] = _resize(depth["agentview"], self.size, nearest=True)
        s["depth_w"] = _resize(depth["wrist"], self.size, nearest=True)

    @torch.no_grad()
    def move_cond(self, ids, actions: np.ndarray) -> None:
        """Imagine each slot's VLM move with the command-conditioned model: one window, conditioned on the command
        (displacement at ``steps_for``'s pace, and the gripper after it), its last frame the outcome."""
        from vlmrl.flexpi.cond import command_features
        from vlmrl.flexpi.imagine import imagine
        ss = [self.slots[int(i)] for i in ids]
        acts = np.asarray(actions, np.float64).reshape(len(ids), -1)
        disp = np.stack([VLM_TO_WORLD @ np.clip(a[:3], -self.max_delta, self.max_delta) / 100.0 for a in acts])
        grip = np.array([s["grip"] if abs(a[3]) < 1e-6 else (1.0 if a[3] < 0 else -1.0) for s, a in zip(ss, acts)])
        n = steps_for(np.linalg.norm(disp, axis=1), horizon=self.fp.horizon)
        anc = self.fp.anchors([self._inputs(s) for s in ss], [self.fp.prompt(s["instruction"]) for s in ss])
        anc["cmd"] = torch.as_tensor(command_features(self.fp, disp, n, grip), dtype=torch.float32, device=self.fp.device)
        x = imagine(self.fp, anc, steps=self.steps, cfg=self.cfg)
        frames = self.fp.decode(x["v"])
        k = np.full(len(ss), frames.shape[1] - 1)
        depth = self._pointmap_depth(x["p"], k)
        for j, s in enumerate(ss):
            self._show(s, frames[j, -1], depth[j])
            before = s["state"][:3].copy()
            closed_before = s["grip"] > 0
            s["state"][:3] += disp[j]
            s["grip"] = float(grip[j])
            s["state"][6:8] = (CLOSED, -CLOSED) if grip[j] > 0 else (OPEN, -OPEN)
            s["moved"] = VLM_TO_WORLD.T @ disp[j] * 100.0
            s["steps"] += int(n[j]) + (GRIP_STEPS if (grip[j] > 0) != closed_before else 0)
            if "entities" in s:
                s["entities"].update(before, s["state"][:3], closed_before, grip[j] > 0)

    def move(self, ids, actions: np.ndarray) -> None:
        """Imagine each slot's VLM move: the move with the gripper as it was, then a grip change in place."""
        if self.cond:
            return self.move_cond(ids, actions)
        disp, n, old, grip = self.plan(ids, actions)
        self.advance(ids, self.chunks_for(ids, disp, n, old), old, np.ceil(n / 4).astype(int))
        self.toggle(ids, grip)

    def toggle(self, ids, grip) -> None:
        """Close or open the fingers in place where ``grip`` differs from the slot's (a stationary chunk)."""
        tog = [j for j, i in enumerate(ids) if grip[j] != self.slots[int(i)]["grip"]]
        if tog:
            sub, g = [ids[j] for j in tog], np.asarray(grip)[tog]
            ch = self.chunks_for(sub, np.zeros((len(tog), 3)), np.full(len(tog), GRIP_STEPS), g)
            self.advance(sub, ch, g, np.full(len(tog), int(np.ceil(GRIP_STEPS / 4))))

    # ------------------------------------------------------------------ protocol
    def wam_init(self, msg):
        """New episodes; the episodes of all but the last earlier ``wam_init`` are forgotten (a trainer's rollouts are
        done with them by then)."""
        self._epoch += 1
        self.slots = {i: s for i, s in self.slots.items() if s["epoch"] >= self._epoch - 1}
        ids = [self.start(st["task"], int(st["index"]), st["instruction"], st.get("objects"))
               for st in msg["start_states"]]
        return {"ids": ids, "frames": [self.vlm_frame(self.slots[i]) for i in ids]}

    @torch.no_grad()
    def wam_step(self, msg):
        ids, acts = [int(i) for i in msg["ids"]], np.asarray(msg["actions"], np.float64).reshape(len(msg["ids"]), -1)
        sc = {k: [] for k in SCORES}
        for b in range(0, len(ids), self.batch):
            sub = ids[b:b + self.batch]
            self.move(sub, acts[b:b + self.batch])
            ss = [self.slots[i] for i in sub]
            for k, v in self.scores(ss, [s["task"] for s in ss], [s["index"] for s in ss]).items():
                sc[k].append(v)
        sc = {k: np.concatenate(v) for k, v in sc.items()}
        ss = [self.slots[i] for i in ids]
        extras = {"state": np.stack([np.r_[s["state"][:3] * 100.0, float(np.clip(s["state"][6] / 0.04, 0, 1))]
                                     for s in ss]).astype(np.float32),
                  "moved": np.stack([s.get("moved", np.zeros(3)) for s in ss]).astype(np.float32),
                  "done": np.zeros(len(ids)) if self.cond else np.ones(len(ids)), "success": np.zeros(len(ids), bool),
                  **sc}
        if self.cond:
            extras["objects"] = [s["entities"].lines(s["state"][:3]) if "entities" in s else [] for s in ss]
            extras["goal_progress"] = np.array([s["entities"].progress() if "entities" in s else 0.0 for s in ss],
                                               np.float32)
        return {"ids": ids, "frames": [self.vlm_frame(s) for s in ss], "extras": extras}

    @torch.no_grad()
    def _pointmap_depth(self, latents_p, k) -> list[dict]:
        """The depth (uint16 mm) of the agentview and wrist slots at imagined frame ``k[j]`` from the imagined pointmap
        (its z channel: camera-frame depth, normalized to [-1, 1] over [0, 1.5] m)."""
        from vlmrl.flexpi.runtime import split_views
        comp = self.fp.decode(latents_p)                                           # [B, T, 448, 512, 3] uint8
        out = []
        for j in range(comp.shape[0]):
            z = comp[j, k[j], ..., 2].astype(np.float32) / 255.0 * 1.5               # metres
            mm = np.clip(z * 1000.0, 0, 65535).astype(np.uint16)[..., None]
            out.append({key: v[..., 0] for key, v in split_views(mm).items()})
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--intrinsics", required=True)
    p.add_argument("--adapter", default=None, help="the LoRA action-conditioned model (flexpi_wm_train.py)")
    p.add_argument("--cond", default=None, help="a command-conditioned model (flexpi_cond_train.py) instead")
    p.add_argument("--cfg", type=float, default=1.0, help="its classifier-free guidance weight")
    p.add_argument("--steps", type=int, default=8, help="denoising steps per imagined move (--cond)")
    p.add_argument("--starts", required=True, help="scripts/flexpi_starts.py's output")
    p.add_argument("--batch", type=int, default=16, help="moves imagined together")
    p.add_argument("--value", default=None, help="scripts/flexpi_value.py's head (the value score)")
    p.add_argument("--port", type=int, default=8780)
    a = p.parse_args()
    from vlmrl.envs.remote import serve
    from vlmrl.flexpi.runtime import FlexPi
    assert bool(a.adapter) != bool(a.cond), "one of --adapter / --cond"
    fp = FlexPi(a.repo, a.ckpt, intrinsics=a.intrinsics, adapter=a.adapter)
    if a.cond:
        from vlmrl.flexpi import cond
        cond.load(fp.model, a.cond)
    w = ImaginedLibero(fp, a.starts, batch=a.batch, value=a.value, cond=bool(a.cond), cfg=a.cfg, steps=a.steps)
    serve({"/wam/init": w.wam_init, "/wam/step": w.wam_step}, a.port)


if __name__ == "__main__":
    main()
