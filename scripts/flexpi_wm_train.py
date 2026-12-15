"""Fine-tune Flex-π into an action-conditioned world model (LoRA), on episodes recorded by scripts/flexpi_collect.py.

Runs in Flex-π's environment. Each sample is a 32-step window of an episode: the first frame (agentview + wrist RGB,
depth), the 8-D state, the instruction, the 32 executed actions, and the 8 later frames at stride 4 (what Flex-π
predicts). On ``--p-cond`` of the samples the visual streams read the action stream, given clean (timestep 0), two
ways (``vlmrl.flexpi.runtime.enable_action_conditioning``: the joint attention mask, and Wan's own action
cross-attention through a new action embedding, trained with the adapters at ``--embed-lr-mult`` times the learning
rate), and only the visual streams' flow-matching losses train; the others keep Flex-π's own joint
objective (one-way attention, all four losses), so the policy it was is not overwritten. LoRA (rank ``--rank``) on the
attention and FFN Linears of both MoT experts, as Flex-π's own LoRA recipe; the frozen encoders (Wan VAE, DINOv3,
pointmap) and umT5 are not trained. Saves the adapters (``flexpi.models.lora.adapter_payload``) to ``--out``; load them
with ``FlexPi(..., adapter=...)``. Several GPUs: ``torchrun --nproc-per-node 2 scripts/flexpi_wm_train.py ...``
(``--accum`` samples per GPU per step).
"""
from __future__ import annotations

import argparse
import glob
import os
import time

import numpy as np
import torch
import torch.nn.functional as F


def garbled(frames: np.ndarray) -> np.ndarray:
    """Frames [T, H, W, 3] that came out of the renderer as noise (over 1% saturated magenta pixels; the server
    records some, cause not found)."""
    f = frames.astype(np.int16)
    return ((f[..., 0] > 180) & (f[..., 1] < 80) & (f[..., 2] > 180)).mean(axis=(1, 2)) > 0.01


class Windows:
    """32-step windows of recorded episodes, as Flex-π training samples."""

    def __init__(self, fp, paths, horizon: int = 32, stride: int = 4, cache: int = 64):
        self.fp, self.E, self.h, self.stride = fp, fp.E, horizon, stride
        self.paths = sorted(paths)
        self.index, self.group = [], {}                 # windows (file, first frame); a branch file's start-state group
        self.garbled = 0
        for i, p in enumerate(self.paths):
            with np.load(p, allow_pickle=False) as d:
                ft, na = d["frame_t"], len(d["action"])
                if "group" in d.files:
                    self.group[i] = int(d["group"])
                bad = garbled(d["agentview"]) | garbled(d["wrist"])
            T = horizon // stride
            for f in range(len(ft) - T):
                if ft[f] + horizon <= na and ft[f + T] == ft[f] + horizon:
                    if bad[f:f + T + 1].any():
                        self.garbled += 1
                        continue
                    self.index.append((i, f))
        self._cache: dict = {}
        self.cache_size = cache
        self.K = self.E._load_eval_camera_intrinsics(fp.cfg)

    def counterfactual(self, k: int) -> int | None:
        """Another branch's window from the same start state and frame as window ``k`` (``None`` if there is none)."""
        i, f = self.index[k]
        if i not in self.group:
            return None
        if not hasattr(self, "_by_group"):
            self._by_group = {}
            for j, (i2, f2) in enumerate(self.index):
                if i2 in self.group:
                    self._by_group.setdefault((self.group[i2], f2), []).append(j)
        others = [j for j in self._by_group.get((self.group[i], f), []) if self.index[j][0] != i]
        return others[0] if others else None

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
    sample's (the validation's wrong-action control). As ``FlexPi._base_training_loss``: targets ``noise - x0``,
    clean first frames, padded action channels zeroed and left out of the action loss, the config's loss weights."""
    from flexpi.models.flexpi import _action_mse_per_step
    m = fp.model
    with torch.no_grad():
        inp = m.build_inputs(sample)
    if action is not None:
        inp["action"] = action
    x_v, x_d, x_p = inp["input_latents"], inp["dino_features"], inp["pointmap_raw"]
    a = m._zero_padded_action(inp["action"].to(fp.device, torch.bfloat16))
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
    xt["a"] = a if cond else m._zero_padded_action(xt["a"])
    m.act_cond = cond
    try:
        pv, pd, pp, pa = m._predict_joint_noise_unified_impl(
            latents_video=xt["v"], latents_dino=xt["d"], latents_pointmap=xt["p"], latents_action=xt["a"],
            timestep_video=t["v"], timestep_dino=t["d"], timestep_pointmap=t["p"], timestep_action=t["a"],
            context=inp["context"], context_mask=inp["context_mask"],
            fuse_vae_embedding_in_latents=inp["fuse_vae_embedding_in_latents"], gt_action=a if cond else None)
    finally:
        m.act_cond = False
    tgt = {k: noise[k] - x0[k] for k in x0}
    w = lambda k: sch[k].training_weight(t[k]).float().mean()
    out = {"video": m.loss_lambda_video * F.mse_loss(pv[:, :, 1:].float(), tgt["v"][:, :, 1:].float()) * w("v"),
           "dino": m.loss_lambda_dino * F.mse_loss(pd[:, :, 1:].float(), tgt["d"][:, :, 1:].float()) * w("d"),
           "pointmap": m.loss_lambda_pointmap * F.mse_loss(pp[:, :, 1:].float(), tgt["p"][:, :, 1:].float()) * w("p")}
    if not cond:
        pad = getattr(m, "_action_dim_mask", None)
        pad = None if pad is None else pad.to(dev).reshape(1, -1).expand(B, -1)
        la = _action_mse_per_step(pa, m._zero_padded_action(tgt["a"]), pad).mean()
        out["action"] = m.loss_lambda_action * la * w("a")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--intrinsics", required=True)
    p.add_argument("--data", nargs="+", required=True, help="directories of flexpi_collect.py episodes / branches")
    p.add_argument("--p-branch", type=float, default=0.5, help="share of conditioned samples drawn from branches")
    p.add_argument("--out", required=True, help="adapter file (.pt)")
    p.add_argument("--steps", type=int, default=3000, help="optimizer steps")
    p.add_argument("--accum", type=int, default=4, help="samples per optimizer step")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--p-cond", type=float, default=0.75)
    p.add_argument("--holdout", type=float, default=0.05, help="share of episodes held out for the loss check")
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init", default=None, help="continue from this adapter file")
    p.add_argument("--embed-lr-mult", type=float, default=5.0, help="learning rate multiplier of the action embedding")
    a = p.parse_args()
    from flexpi.models.lora import LoRASpec, adapter_payload, apply_lora_trainability, inject_lora

    from vlmrl.flexpi.runtime import FlexPi
    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    if world > 1:                                           # torchrun: one process per GPU, gradients averaged
        import datetime

        import torch.distributed as dist
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60))
    log = print if rank == 0 else (lambda *x, **k: None)
    torch.manual_seed(a.seed + rank)
    rng = np.random.default_rng(a.seed + rank)
    fp = FlexPi(a.repo, a.ckpt, intrinsics=a.intrinsics)
    m = fp.model
    spec = LoRASpec(rank=a.rank, alpha=a.rank, target_modules={
        "video": r"blocks\.\d+\.((self_attn|cross_attn)\.[qkvo]|ffn\.[02])",
        "action": r"blocks\.\d+\.((self_attn|cross_attn)\.[qkvo]|ffn\.[02])"})
    if a.init:                                              # continue from an adapter file
        from flexpi.models.lora import load_adapter
        load_adapter(m, a.init)
    else:
        inject_lora(m, spec, seed=a.seed)
    m.requires_grad_(False)
    apply_lora_trainability(m)
    for n, prm in m.named_parameters():                     # adapters and the action embedding (heads as released)
        prm.requires_grad_(n.endswith(("lora_A", "lora_B")) or "action_embedding" in n)
    m.to(fp.device)
    m.mot.train()
    params = [q for q in m.parameters() if q.requires_grad]
    if world > 1:
        for q in params:
            dist.broadcast(q.data, 0)
    log(f"trainable {sum(q.numel() for q in params) / 1e6:.1f}M on {world} GPU(s)", flush=True)
    hold, train = [], []
    for root in a.data:                                     # the first ``--holdout`` of each directory's files
        paths = sorted(glob.glob(os.path.join(root, "*.npz")))
        n_hold = max(1, int(len(paths) * a.holdout))
        hold, train = hold + paths[:n_hold], train + paths[n_hold:]
    data, val = Windows(fp, train), Windows(fp, hold)
    branch_w = [k for k, (i, _) in enumerate(data.index) if i in data.group]
    log(f"{len(train)} files, {len(data)} windows ({len(branch_w)} from branches, {data.garbled} with garbled frames "
        f"left out); held out {len(hold)} files, {len(val)} windows", flush=True)
    emb = [q for n, q in m.named_parameters() if q.requires_grad and "action_embedding" in n]
    rest = [q for n, q in m.named_parameters() if q.requires_grad and "action_embedding" not in n]
    opt = torch.optim.AdamW([{"params": rest}, {"params": emb, "lr": a.lr * a.embed_lr_mult}], lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100))
    vr = np.random.default_rng(a.seed)
    val_idx = vr.choice(len(val), size=min(48, len(val)), replace=False)
    cf = [(k, o) for k in range(len(val)) if (o := val.counterfactual(k)) is not None]
    cf = [cf[i] for i in vr.choice(len(cf), size=min(48, len(cf)), replace=False)] if cf else []

    def own_vs_other(pairs):
        own, other = [], []
        for j in range(rank, len(pairs), world):
            k, o = pairs[j]
            s, s2 = val.sample(int(k)), val.sample(int(o))
            for acts, acc in ((s["action"], own), (s2["action"], other)):
                torch.manual_seed(int(k))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    acc.append(float(loss_fn(fp, s, True, action=acts.to(fp.device))["video"]))
        if world > 1:
            parts = [None] * world
            dist.all_gather_object(parts, (own, other))
            own, other = sum((p[0] for p in parts), []), sum((p[1] for p in parts), [])
        own, other = np.array(own), np.array(other)
        return {"own": round(float(own.mean()), 5), "other": round(float(other.mean()), 5),
                "own_lower": round(float(np.mean(own < other)), 3)} if len(own) else {}

    def validate():
        """Video loss of the action-conditioned mode with each window's own actions and with another's (same noise):
        a model that uses its action input fits its own actions better. ``windows``: another held-out window's
        actions; ``branches``: another branch's from the same start state (the counterfactual)."""
        m.mot.eval()
        rng_state = torch.random.get_rng_state(), torch.cuda.get_rng_state()
        with torch.no_grad():
            out = {"windows": own_vs_other([(int(val_idx[j]), int(val_idx[(j + 1) % len(val_idx)]))
                                            for j in range(len(val_idx))]),
                   "branches": own_vs_other(cf)}
        m.mot.train()
        torch.random.set_rng_state(rng_state[0])
        torch.cuda.set_rng_state(rng_state[1])
        return out

    log("val before", validate(), flush=True)
    t0, hist = time.time(), []
    for step in range(1, a.steps + 1):
        opt.zero_grad(set_to_none=True)
        tot = {}
        for _ in range(a.accum):
            cond = bool(rng.random() < a.p_cond)
            pick = branch_w if branch_w and cond and rng.random() < a.p_branch else range(len(data))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses = loss_fn(fp, data.sample(int(pick[int(rng.integers(len(pick)))])), cond)
            (sum(losses.values()) / a.accum).backward()
            for k, v in losses.items():
                tot.setdefault(f"{'c' if cond else 'u'}_{k}", []).append(float(v))
        if world > 1:
            for q in params:
                if q.grad is None:
                    q.grad = torch.zeros_like(q)
                dist.all_reduce(q.grad)
                q.grad /= world
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        hist.append(tot)
        if step % 25 == 0:
            keys = sorted({k for h in hist[-25:] for k in h})
            log(f"step {step} {time.time() - t0:.0f}s " + " ".join(
                f"{k} {np.mean([x for h in hist[-25:] for x in h.get(k, [])]):.4f}" for k in keys), flush=True)
        if step % a.save_every == 0 or step == a.steps:
            if rank == 0:
                torch.save(adapter_payload(m, step=step, base_ckpt=a.ckpt), a.out)
            log(f"saved {a.out} at step {step}; val {validate()}", flush=True)

if __name__ == "__main__":
    main()
