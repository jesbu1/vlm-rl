"""Fine-tune Flex-π into an action-conditioned world model (LoRA), on episodes recorded by scripts/flexpi_collect.py.

Runs in Flex-π's environment. Each sample is a 32-step window of an episode: the first frame (agentview + wrist RGB,
depth), the 8-D state, the instruction, the 32 executed actions, and the 8 later frames at stride 4 (what Flex-π
predicts). The joint attention mask is changed so the future video, DINO and pointmap tokens attend to the action
block (``vlmrl.flexpi.runtime.enable_action_conditioning``), the action stream is given clean (timestep 0) and only the
visual streams' flow-matching losses train, on ``--p-cond`` of the samples; the others keep Flex-π's own joint
objective (one-way attention, all four losses), so the policy it was is not overwritten. LoRA (rank ``--rank``) on the
attention and FFN Linears of both MoT experts, as Flex-π's own LoRA recipe; the frozen encoders (Wan VAE, DINOv3,
pointmap) and umT5 are not trained. Saves the adapters (``flexpi.models.lora.adapter_payload``) to ``--out``; load them
with ``FlexPi(..., adapter=...)``.
"""
from __future__ import annotations

import argparse
import glob
import os
import time

import numpy as np
import torch
import torch.nn.functional as F


class Windows:
    """32-step windows of recorded episodes, as Flex-π training samples."""

    def __init__(self, fp, paths, horizon: int = 32, stride: int = 4, cache: int = 64):
        self.fp, self.E, self.h, self.stride = fp, fp.E, horizon, stride
        self.paths = sorted(paths)
        self.index = []
        for i, p in enumerate(self.paths):
            with np.load(p, allow_pickle=False) as d:
                ft, na = d["frame_t"], len(d["action"])
            for f in range(len(ft) - horizon // stride):
                if ft[f] + horizon <= na and ft[f + horizon // stride] == ft[f] + horizon:
                    self.index.append((i, f))
        self._cache: dict = {}
        self.cache_size = cache
        self.K = self.E._load_eval_camera_intrinsics(fp.cfg)

    def __len__(self):
        return len(self.index)

    def _episode(self, i):
        if i not in self._cache:
            if len(self._cache) >= self.cache_size:
                self._cache.pop(next(iter(self._cache)))
            with np.load(self.paths[i], allow_pickle=False) as d:
                self._cache[i] = {k: d[k] for k in d.files}
        return self._cache[i]

    def sample(self, k: int) -> dict:
        """The window as a batch-1 sample in Flex-π's training format (``FlexPi.build_inputs``)."""
        i, f = self.index[k]
        d, E, fp = self._episode(i), self.E, self.fp
        T = self.h // self.stride + 1
        per_cam = None
        for j in range(f, f + T):
            fake = {"agentview_image": np.ascontiguousarray(d["agentview"][j][::-1, ::-1]),
                    "robot0_eye_in_hand_image": np.ascontiguousarray(d["wrist"][j][::-1, ::-1]),
                    "robot0_eef_pos": np.zeros(3), "robot0_eef_quat": np.array([0, 0, 0, 1.0]),
                    "robot0_gripper_qpos": np.zeros(2)}
            _, _, _, pc = E._obs_to_model_input(fake, cfg=fp.cfg, processor=fp.processor, width=fp.W, height=fp.H,
                                                device="cpu", dtype=torch.float32)
            per_cam = {c: [v] for c, v in pc.items()} if per_cam is None else {c: per_cam[c] + [pc[c]] for c in pc}
        per_cam = {c: torch.stack(v, 2) for c, v in per_cam.items()}                       # [1, 3, T, h, w]
        g = lambda a, hw: E._depth_to_grid(np.asarray(a), hw)
        hi = torch.stack([g(d["depth_agentview"][j], fp.depth_hw["image"]) for j in range(f, f + T)])[None]
        wr = torch.stack([g(d["depth_wrist"][j], fp.depth_hw["wrist_image"]) for j in range(f, f + T)])[None]
        t0 = int(d["frame_t"][f])
        act = torch.as_tensor(d["action"][t0:t0 + self.h], dtype=torch.float32)[None]
        z = fp.codec.from_env(act, like=torch.zeros(1, self.h, int(fp.cfg.data.train.processor.action_output_dim)))
        proprio = E._normalize_proprio(np.asarray(d["state"][f], np.float32), fp.processor)    # [1, 32]
        ctx, cmask = fp.encode_text(fp.prompt(str(d["instruction"])))
        return {"per_cam": per_cam, "per_cam_depth": {"cam_high": hi, "cam_left_wrist": wr,
                                                      "cam_right_wrist": torch.zeros_like(wr)},
                "camera_intrinsics": self.K, "action": z, "proprio": proprio[:, None], "context": ctx,
                "context_mask": cmask}


def loss_fn(fp, sample, cond: bool, action=None):
    """Flow-matching losses of one sample; ``cond``: the action stream clean and visible to the visual streams, visual
    losses only; otherwise Flex-π's joint objective. ``action``: give these (normalized) actions instead of the
    sample's (the validation's wrong-action control)."""
    m = fp.model
    with torch.no_grad():
        inp = m.build_inputs(sample)
    if action is not None:
        inp["action"] = action
    x_v, x_d, x_p = inp["input_latents"], inp["dino_features"], inp["pointmap_raw"]
    a = inp["action"].to(fp.device, torch.bfloat16)
    B, dev = x_v.shape[0], fp.device
    sch = {"v": m.train_video_scheduler, "d": m.train_dino_scheduler, "p": m.train_pointmap_scheduler,
           "a": m.train_action_scheduler}
    x0 = {"v": x_v, "d": x_d, "p": x_p, "a": a}
    t = {k: s.sample_training_t(B, dev, torch.bfloat16) for k, s in sch.items()}
    if cond:
        t["a"] = torch.zeros_like(t["a"])
    noise = {k: torch.randn_like(v) for k, v in x0.items()}
    xt = {k: sch[k].add_noise(x0[k], noise[k], t[k]) for k in x0}
    for k in ("v", "d", "p"):                                         # the first frame is the observation
        xt[k][:, :, 0:1] = x0[k][:, :, 0:1]
    xt["a"] = a if cond else xt["a"]
    m.act_cond = cond
    pv, pd, pp, pa = m._predict_joint_noise_unified_impl(
        latents_video=xt["v"], latents_dino=xt["d"], latents_pointmap=xt["p"], latents_action=xt["a"],
        timestep_video=t["v"], timestep_dino=t["d"], timestep_pointmap=t["p"], timestep_action=t["a"],
        context=inp["context"], context_mask=inp["context_mask"], fuse_vae_embedding_in_latents=True)
    m.act_cond = False
    tgt = {k: noise[k] - x0[k] for k in x0}
    w = lambda k: sch[k].training_weight(t[k]).float().mean()
    out = {"video": F.mse_loss(pv[:, :, 1:].float(), tgt["v"][:, :, 1:].float()) * w("v"),
           "dino": F.mse_loss(pd[:, :, 1:].float(), tgt["d"][:, :, 1:].float()) * w("d"),
           "pointmap": F.mse_loss(pp[:, :, 1:].float(), tgt["p"][:, :, 1:].float()) * w("p")}
    if not cond:
        out["action"] = F.mse_loss(pa.float(), tgt["a"].float()) * w("a")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--intrinsics", required=True)
    p.add_argument("--data", required=True, help="directory of flexpi_collect.py episodes")
    p.add_argument("--out", required=True, help="adapter file (.pt)")
    p.add_argument("--steps", type=int, default=3000, help="optimizer steps")
    p.add_argument("--accum", type=int, default=4, help="samples per optimizer step")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--p-cond", type=float, default=0.75)
    p.add_argument("--holdout", type=float, default=0.05, help="share of episodes held out for the loss check")
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    from flexpi.models.lora import LoRASpec, adapter_payload, apply_lora_trainability, inject_lora

    from vlmrl.flexpi.runtime import FlexPi
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    fp = FlexPi(a.repo, a.ckpt, intrinsics=a.intrinsics)
    m = fp.model
    spec = LoRASpec(rank=a.rank, alpha=a.rank, target_modules={
        "video": r"blocks\.\d+\.((self_attn|cross_attn)\.[qkvo]|ffn\.[02])",
        "action": r"blocks\.\d+\.((self_attn|cross_attn)\.[qkvo]|ffn\.[02])"})
    inject_lora(m, spec, seed=a.seed)
    m.requires_grad_(False)
    apply_lora_trainability(m)
    for n, prm in m.named_parameters():                     # adapters only (the heads stay as released)
        prm.requires_grad_(n.endswith(("lora_A", "lora_B")))
    m.to(fp.device)
    m.mot.train()
    params = [q for q in m.parameters() if q.requires_grad]
    print(f"trainable {sum(q.numel() for q in params) / 1e6:.1f}M", flush=True)
    paths = sorted(glob.glob(os.path.join(a.data, "*.npz")))
    n_hold = max(1, int(len(paths) * a.holdout))
    hold, train = paths[:n_hold], paths[n_hold:]
    data, val = Windows(fp, train), Windows(fp, hold)
    print(f"{len(train)} episodes, {len(data)} windows; held out {len(hold)} episodes, {len(val)} windows", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100))
    val_idx = rng.choice(len(val), size=min(48, len(val)), replace=False)

    def validate():
        """Video loss of the action-conditioned mode with each window's own actions and with another window's (same
        noise): a model that uses its action input fits its own actions better."""
        m.mot.eval()
        own, other = [], []
        with torch.no_grad():
            for j, k in enumerate(val_idx):
                s, s2 = val.sample(int(k)), val.sample(int(val_idx[(j + 1) % len(val_idx)]))
                for acts, acc in ((s["action"], own), (s2["action"], other)):
                    torch.manual_seed(int(k))
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        acc.append(float(loss_fn(fp, s, True, action=acts.to(fp.device))["video"]))
        m.mot.train()
        own, other = np.array(own), np.array(other)
        return {"video_loss_own_actions": float(own.mean()), "other_actions": float(other.mean()),
                "own_lower": float(np.mean(own < other))}

    print("val before", validate(), flush=True)
    t0, hist = time.time(), []
    for step in range(1, a.steps + 1):
        opt.zero_grad(set_to_none=True)
        tot = {}
        for _ in range(a.accum):
            cond = bool(rng.random() < a.p_cond)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses = loss_fn(fp, data.sample(int(rng.integers(len(data)))), cond)
            (sum(losses.values()) / a.accum).backward()
            for k, v in losses.items():
                tot[f"{'c' if cond else 'u'}_{k}"] = tot.get(f"{'c' if cond else 'u'}_{k}", 0) + float(v) / a.accum
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        hist.append(tot)
        if step % 25 == 0:
            keys = sorted({k for h in hist[-25:] for k in h})
            print(f"step {step} {time.time() - t0:.0f}s " + " ".join(
                f"{k} {np.mean([h[k] for h in hist[-25:] if k in h]):.4f}" for k in keys), flush=True)
        if step % a.save_every == 0 or step == a.steps:
            torch.save(adapter_payload(m, step=step, base_ckpt=a.ckpt), a.out)
            print(f"saved {a.out} at step {step}; val {validate()}", flush=True)


if __name__ == "__main__":
    main()
