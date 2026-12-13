"""Flex-π fine-tuned as an action-conditioned world model (``scripts/flexpi_wm_train.py``), behind ``RemoteWAM``'s
protocol: VLM-RL whose moves are imagined instead of simulated. Runs in Flex-π's environment:

    python -m vlmrl.flexpi.wam --repo <flex-pi> --ckpt <step_N.pt> --intrinsics <json> --adapter wm_lora.pt \\
        --data <flex-pi/libero_mujoco3.3.2_depth> --port 8780

A move ``(dx, dy, dz cm, grip)`` in ``vlmrl.envs.libero``'s frame becomes one Flex-π action chunk steered onto it
(``trust``, from the current imagined observation), and the fine-tuned model imagines the next 32 steps given that
chunk; the frame at the move's end (stride 4) is the next observation. A grip change follows as in the simulator: a
second, stationary chunk with the new grip (``GRIP_STEPS``). The next state is approximate: the agentview and
wrist views are cut from the imagined composite and resized back, depth comes from the imagined pointmap, and the
hand's pose is dead-reckoned from the chunk (``GAIN``; rotations summed at OSC's 0.5 rad scale).

Start states: frames of Flex-π's LIBERO dataset, ``{"suite", "episode", "t"}``. ``extras["goal_sim"]``: cosine
similarity of the imagined frame's DINOv3 features to the mean features of the task's successful final frames (every
dataset episode ends in success), a reward for imagined rollouts (``reward=goal_sim``).
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np
import torch

from vlmrl.flexpi.server import VLM_TO_WORLD
from vlmrl.flexpi.steer import GAIN, Steer, steps_for

OPEN, CLOSED = 0.039, 0.010            # finger joint position (m) of an open / closed Panda gripper
GRIP_STEPS = 12                        # steps to close or open the fingers in place (the simulator's 10, stride 4)


def _resize(img: np.ndarray, size: int, nearest: bool = False) -> np.ndarray:
    from PIL import Image
    im = Image.fromarray(img)
    return np.asarray(im.resize((size, size), Image.NEAREST if nearest else Image.BILINEAR))


class ImaginedLibero:
    def __init__(self, fp, data_root: str, max_delta: float = 15.0, image_size: int = 256, radius: float = 0.03):
        self.fp, self.root, self.max_delta, self.size, self.radius = fp, data_root, max_delta, image_size, radius
        self.slots: dict[int, dict] = {}
        self._ids = itertools.count()
        self._epoch = 0                    # wam_init calls so far: slots of older ones are dropped
        self._episodes: dict = {}
        self._goal_feat: dict = {}

    # ------------------------------------------------------------------ data
    def _episode(self, suite, ep):
        from vlmrl.flexpi import data as D
        key = (suite, ep)
        if key not in self._episodes:
            if len(self._episodes) > 64:
                self._episodes.pop(next(iter(self._episodes)))
            self._episodes[key] = D.episode(self.root, suite, ep, size=self.size)
        return self._episodes[key]

    @torch.no_grad()
    def _dino(self, inputs) -> torch.Tensor:
        """Mean-pooled DINOv3 features of the observations' agentview and wrist cameras [B, 768]."""
        m = self.fp.model
        per_cam = {k: torch.cat([i["per_cam"][k] for i in inputs]).to(self.fp.device, torch.bfloat16).unsqueeze(2)
                   for k in inputs[0]["per_cam"]}
        f = m.dino_encoder.encode_video(video=None, per_cam=per_cam, concat_mode="robotwin", **m._dino_encode_kwargs(),
                                        first_frame_only=True)                   # [B, D, 1, P, 1]
        return torch.nn.functional.normalize(f.float().mean(dim=(2, 3, 4)), dim=-1)

    def _goal(self, suite, task_index):
        """Mean DINO features of the task's dataset episodes' final frames (all successful)."""
        from vlmrl.flexpi import data as D
        key = (suite, task_index)
        if key not in self._goal_feat:
            eps = D.episodes_of_task(self.root, suite, task_index)[:8]
            inps = []
            for e in eps:
                d = self._episode(suite, e)
                inps.append(self.fp.inputs_from_frames(d["rgb"]["cam_high"][-1], d["rgb"]["cam_left_wrist"][-1],
                                                       d["state"][-1], d["depth"]["cam_high"][-1],
                                                       d["depth"]["cam_left_wrist"][-1]))
            self._goal_feat[key] = torch.nn.functional.normalize(self._dino(inps).mean(0), dim=-1)
        return self._goal_feat[key]

    # ------------------------------------------------------------------ views
    def vlm_frame(self, s) -> np.ndarray:
        return np.ascontiguousarray(s["agent"][:, ::-1])         # the dataset's view rotated back, upright

    def _inputs(self, s):
        return self.fp.inputs_from_frames(s["agent"], s["wrist"], s["state"], s["depth_a"], s["depth_w"])

    def _obs_extras(self, s) -> dict:
        return {"state": np.r_[s["state"][:3] * 100.0, float(np.clip(s["state"][6] / 0.04, 0, 1))].astype(np.float32),
                "moved": s.get("moved", np.zeros(3)).astype(np.float32), "goal_sim": s.get("goal_sim", 0.0)}

    # ------------------------------------------------------------------ slots
    def start(self, suite, task_index, instruction, agent, wrist, depth_a, depth_w, state) -> int:
        """A new imagined episode from an observation (dataset-convention frames, as ``FlexPi.inputs_from_frames``)."""
        sid = next(self._ids)
        s = {"suite": suite, "task_index": int(task_index), "instruction": str(instruction), "agent": agent,
             "wrist": wrist, "depth_a": depth_a, "depth_w": depth_w, "state": np.asarray(state, np.float64).copy(),
             "steps": 0, "epoch": self._epoch}
        s["grip"] = -1.0 if s["state"][6] > 0.02 else 1.0
        self.slots[sid] = s
        return sid

    @torch.no_grad()
    def advance(self, ids, chunks: np.ndarray, grip: np.ndarray, k: np.ndarray) -> None:
        """Imagine the next 32 steps of each slot given its action chunk [n, 32, 7]; the imagined frame ``k`` (stride
        4, the chunk's first ``4 k`` steps executed) becomes the slot's observation."""
        from vlmrl.flexpi.runtime import split_views
        ss = [self.slots[int(i)] for i in ids]
        out = self.fp.imagine([self._inputs(s) for s in ss], [self.fp.prompt(s["instruction"]) for s in ss],
                              given_action=chunks)
        k = np.minimum(np.asarray(k, int), out["frames"].shape[1] - 1)
        depth = self._pointmap_depth(out["latents"]["p"])
        for j, (s, ch) in enumerate(zip(ss, chunks)):
            views = split_views(out["frames"][j, k[j]])
            s["agent"], s["wrist"] = _resize(views["agentview"], self.size), _resize(views["wrist"], self.size)
            s["depth_a"] = _resize(depth[j][k[j]]["agentview"], self.size, nearest=True)
            s["depth_w"] = _resize(depth[j][k[j]]["wrist"], self.size, nearest=True)
            done = np.asarray(ch[:4 * k[j]], np.float64)
            moved = (done[:, :3] * GAIN).sum(0)
            s["state"][:3] += moved
            s["state"][3:6] += 0.5 * done[:, 3:6].sum(0)
            s["grip"] = float(grip[j])
            s["state"][6:8] = (CLOSED, -CLOSED) if grip[j] > 0 else (OPEN, -OPEN)
            s["moved"] = VLM_TO_WORLD.T @ moved * 100.0
            s["steps"] += 4 * int(k[j])
        feats = self._dino([self._inputs(s) for s in ss])
        for s, f in zip(ss, feats):
            s["goal_sim"] = float(f @ self._goal(s["suite"], s["task_index"]))

    def goal_sim(self, frames: list[dict], suite, task_index) -> np.ndarray:
        """``goal_sim`` of observations (``{"agent", "wrist", "state", "depth_a", "depth_w"}``) of one task."""
        f = self._dino([self._inputs(x) for x in frames])
        return (f @ self._goal(suite, task_index)).cpu().numpy()

    def _steered(self, ids, disp, n, grip):
        """One trust-steered chunk per slot toward ``disp`` (m) over ``n`` steps, imagined; the observation moves to the
        chunk's step ``4 ceil(n / 4)``."""
        ss = [self.slots[int(i)] for i in ids]
        steer = Steer(disp=disp, n=n, grip=grip, method="trust", seg=None, radius=self.radius)
        chunks = self.fp.chunks([self._inputs(s) for s in ss], [self.fp.prompt(s["instruction"]) for s in ss], steer)
        self.advance(ids, chunks, grip, np.ceil(np.asarray(n) / 4).astype(int))

    # ------------------------------------------------------------------ protocol
    def wam_init(self, msg):
        """New episodes; the episodes of all but the last earlier ``wam_init`` are forgotten (a trainer's rollouts are
        done with them by then)."""
        self._epoch += 1
        self.slots = {i: s for i, s in self.slots.items() if s["epoch"] >= self._epoch - 1}
        ids, frames = [], []
        for st in msg["start_states"]:
            d = self._episode(st["suite"], int(st["episode"]))
            t = int(st.get("t", 0))
            sid = self.start(st["suite"], d["task_index"], d["instruction"], d["rgb"]["cam_high"][t],
                             d["rgb"]["cam_left_wrist"][t], d["depth"]["cam_high"][t], d["depth"]["cam_left_wrist"][t],
                             d["state"][t])
            ids.append(sid)
            frames.append(self.vlm_frame(self.slots[sid]))
        return {"ids": ids, "frames": frames}

    @torch.no_grad()
    def wam_step(self, msg):
        ids = [int(i) for i in msg["ids"]]
        acts = np.asarray(msg["actions"], np.float64).reshape(len(ids), -1)
        ss = [self.slots[i] for i in ids]
        disp = np.stack([VLM_TO_WORLD @ np.clip(a[:3], -self.max_delta, self.max_delta) / 100.0 for a in acts])
        grip = np.array([s["grip"] if abs(a[3]) < 1e-6 else (1.0 if a[3] < 0 else -1.0) for s, a in zip(ss, acts)])
        old = np.array([s["grip"] for s in ss])
        n = np.minimum(steps_for(np.linalg.norm(disp, axis=1), horizon=self.fp.horizon), self.fp.horizon)
        self._steered(ids, disp, n, old)                                # the move with the gripper as it was
        tog = [j for j in range(len(ids)) if grip[j] != old[j]]         # then the fingers close or open in place
        if tog:
            self._steered([ids[j] for j in tog], np.zeros((len(tog), 3)), np.full(len(tog), GRIP_STEPS), grip[tog])
        ex = [self._obs_extras(s) for s in ss]
        extras = {key: np.stack([e[key] for e in ex]) for key in ex[0]}
        extras.update({"done": np.zeros(len(ids)), "success": np.zeros(len(ids), bool)})
        return {"ids": ids, "frames": [self.vlm_frame(s) for s in ss], "extras": extras}

    @torch.no_grad()
    def _pointmap_depth(self, latents_p) -> list:
        """Per imagined frame, the depth (uint16 mm) of the agentview and wrist slots from the imagined pointmap (its
        z channel: camera-frame depth, normalized to [-1, 1] over [0, 1.5] m)."""
        from vlmrl.flexpi.runtime import split_views
        comp = self.fp.decode(latents_p)                                           # [B, T, 448, 512, 3] uint8
        lo, hi = 0.0, 1.5
        z = (comp[..., 2].astype(np.float32) / 255.0) * (hi - lo) + lo              # metres
        mm = np.clip(z * 1000.0, 0, 65535).astype(np.uint16)[..., None].repeat(3, -1)
        return [[{k: v[..., 0] for k, v in split_views(mm[b, t]).items()} for t in range(mm.shape[1])]
                for b in range(mm.shape[0])]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--intrinsics", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--port", type=int, default=8780)
    a = p.parse_args()
    from vlmrl.envs.remote import serve
    from vlmrl.flexpi.runtime import FlexPi
    fp = FlexPi(a.repo, a.ckpt, intrinsics=a.intrinsics, adapter=a.adapter)
    w = ImaginedLibero(fp, a.data)
    serve({"/wam/init": w.wam_init, "/wam/step": w.wam_step}, a.port)


if __name__ == "__main__":
    main()
