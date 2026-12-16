"""Train Flex-π's command-conditioned imagination (``vlmrl.flexpi.cond``) on recorded windows.

Runs in Flex-π's environment. A sample is a 32-step window (``scripts/flexpi_wm_train.Windows``: the first frame, the
32 executed actions, 8 later frames at stride 4), labelled in hindsight with the hand's realized displacement and
gripper at each future latent frame (``cond.window_command``). Flex-π's flow-matching losses on all four streams in
its joint regime (the action stream reads the whole visual future, at independent noise levels, so its
inverse-dynamics reading stays trained on the futures the conditioned model makes), the visual streams' noise levels
drawn with ``--shift`` (Flex-π's 6 puts most samples where the command barely matters). ``--p-uncond`` of the samples
drop the command (classifier-free guidance at inference). Trains the new command embedding (``--embed-lr``) and,
with ``--rank`` > 0, LoRA adapters on the video expert's attention and FFN Linears (the action expert as released).

Branch groups (``flexpi_collect.py --branch``: one state, K different moves) are the counterfactuals that make the
command matter; ``--p-branch`` of the steps take a whole group (K samples from one state). Validation on held-out
groups: the video loss at fixed noise levels with each branch's own command against another branch's, the same noise
(a model that uses the command fits its own better). Several GPUs: ``torchrun --nproc-per-node N``.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import os
import time

import numpy as np
import torch
import torch.nn.functional as F


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VIS_MIN = 0.0          # the visual streams' lowest training noise level (--vis-min)


def shifted(u: torch.Tensor, shift: float) -> torch.Tensor:
    return shift * u / (1 + (shift - 1) * u)


class Encoded:
    """Windows' encoded inputs (``FlexPi.build_inputs``: VAE / DINOv3 / pointmap latents, context), the ``size``
    most recent kept on the CPU."""

    def __init__(self, fp, windows, size: int = 0):
        self.fp, self.W, self.size, self.cache = fp, windows, size, {}

    def __call__(self, k: int) -> dict:
        if k in self.cache:
            return {n: (v.to(self.fp.device) if torch.is_tensor(v) else v) for n, v in self.cache[k].items()}
        with torch.no_grad():
            inp = self.fp.model.build_inputs(self.W.sample(k))
        if self.size:
            if len(self.cache) >= self.size:
                self.cache.pop(next(iter(self.cache)))
            self.cache[k] = {n: (v.cpu() if torch.is_tensor(v) else v) for n, v in inp.items()}
        return inp


def draw(fp, inp: dict, t_vis=None, shift: float = 3.0, gen: torch.Generator | None = None, idm: bool = False):
    """Noise levels {v, d, p, a} [1] and noise for an encoded window (shared by the two branches of a pair)."""
    dev = fp.device
    rnd = lambda shape: torch.rand(shape, generator=gen).to(dev) if gen is not None else torch.rand(shape, device=dev)
    if idm and t_vis is None:                       # an inverse-dynamics sample: a nearly clean future (all streams)
        t_vis = float(0.3 * rnd((1,)))
    s = {k: (torch.full((1,), float(t_vis), device=dev) if t_vis is not None
             else VIS_MIN + (1 - VIS_MIN) * shifted(rnd((1,)), shift)) for k in ("v", "d", "p")}
    s["a"] = rnd((1,))
    shapes = {"v": inp["input_latents"], "d": inp["dino_features"], "p": inp["pointmap_raw"], "a": inp["action"]}
    noise = {k: (torch.randn(v.shape, generator=gen).to(dev, torch.bfloat16) if gen is not None
                 else torch.randn(v.shape, device=dev, dtype=torch.bfloat16)) for k, v in shapes.items()}
    return s, noise


def losses(fp, inp: dict, cmd: torch.Tensor | None, t_vis=None, shift: float = 3.0, action: bool = True,
           gen: torch.Generator | None = None, idm: bool = False, drawn=None, preds: dict | None = None) -> dict:
    """Flow-matching losses of one encoded window (``Encoded``, batch 1) in the joint regime, conditioned on ``cmd``
    [1, F, DIN] (None: unconditioned). ``t_vis``: a fixed visual noise level (validation) instead of a sampled one;
    ``drawn``: ``draw``'s noise levels and noise to use; ``preds``: filled with the visual predictions and targets."""
    from flexpi.models.flexpi import _action_mse_per_step

    from vlmrl.flexpi.imagine import joint
    m = fp.model
    x0 = {"v": inp["input_latents"], "d": inp["dino_features"], "p": inp["pointmap_raw"],
          "a": m._zero_padded_action(inp["action"].to(fp.device, torch.bfloat16))}
    dev = fp.device
    s, noise = drawn if drawn is not None else draw(fp, inp, t_vis, shift, gen, idm)
    noise = {k: v.to(x0[k].dtype) for k, v in noise.items()}
    xt = {k: ((1 - s[k].view(-1, *[1] * (x0[k].ndim - 1))) * x0[k].float()
              + s[k].view(-1, *[1] * (x0[k].ndim - 1)) * noise[k].float()).to(torch.bfloat16) for k in x0}
    for k in ("v", "d", "p"):
        xt[k][:, :, 0:1] = x0[k][:, :, 0:1]
    xt["a"] = m._zero_padded_action(xt["a"])
    n = m.infer_video_scheduler.num_train_timesteps
    T = {k: (s[k] * n).to(torch.bfloat16) for k in s}
    with joint(m):
        pv, pd, pp, pa = m._predict_joint_noise_unified_impl(
            latents_video=xt["v"], latents_dino=xt["d"], latents_pointmap=xt["p"], latents_action=xt["a"],
            timestep_video=T["v"], timestep_dino=T["d"], timestep_pointmap=T["p"], timestep_action=T["a"],
            context=inp["context"], context_mask=inp["context_mask"],
            fuse_vae_embedding_in_latents=inp["fuse_vae_embedding_in_latents"], cmd=cmd)
    tgt = {k: noise[k].float() - x0[k].float() for k in x0}
    if preds is not None:
        preds.update({k: (pr[:, :, 1:].float(), tgt[k][:, :, 1:]) for k, pr in (("v", pv), ("d", pd), ("p", pp))})
    out = {"video": m.loss_lambda_video * F.mse_loss(pv[:, :, 1:].float(), tgt["v"][:, :, 1:]),
           "dino": m.loss_lambda_dino * F.mse_loss(pd[:, :, 1:].float(), tgt["d"][:, :, 1:]),
           "pointmap": m.loss_lambda_pointmap * F.mse_loss(pp[:, :, 1:].float(), tgt["p"][:, :, 1:])}
    if action:
        pad = getattr(m, "_action_dim_mask", None)
        pad = None if pad is None else pad.to(dev).reshape(1, -1)
        out["action"] = m.loss_lambda_action * _action_mse_per_step(pa, m._zero_padded_action(tgt["a"].to(pa.dtype)),
                                                                    pad).mean()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--intrinsics", required=True)
    p.add_argument("--branches", nargs="*", default=[], help="directories of flexpi_collect.py --branch files")
    p.add_argument("--episodes", nargs="*", default=[], help="directories of flexpi_collect.py episodes")
    p.add_argument("--out", required=True, help="checkpoint file (cond.save)")
    p.add_argument("--init", default=None, help="continue from this checkpoint")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-4, help="LoRA learning rate")
    p.add_argument("--embed-lr", type=float, default=1e-3)
    p.add_argument("--rank", type=int, default=32, help="LoRA rank on the video expert (0: the embedding only)")
    p.add_argument("--shift", type=float, default=3.0)
    p.add_argument("--vis-min", type=float, default=0.0, help="the visual noise level is drawn in [vis_min, 1] (high: "
                                                               "the future must come from the command, not the frames)")
    p.add_argument("--val-levels", type=float, nargs="+", default=[0.5, 0.8, 0.9])
    p.add_argument("--keep", action="store_true", help="also keep every saved checkpoint (<out>_s<step>.pt)")
    p.add_argument("--p-uncond", type=float, default=0.1)
    p.add_argument("--p-branch", type=float, default=0.7, help="share of steps that take a whole branch group")
    p.add_argument("--accum", type=int, default=6, help="samples per GPU per step (a branch group: its size)")
    p.add_argument("--action-weight", type=float, default=1.0)
    p.add_argument("--holdout", type=int, default=24, help="branch groups per directory held out for validation "
                                                           "(its last ones)")
    p.add_argument("--overfit", type=int, default=0, help="train and validate on this many groups (learnability)")
    p.add_argument("--val-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache", type=int, default=0, help="encoded windows kept on the CPU (0: encode every time)")
    p.add_argument("--action-rank", type=int, default=0, help="LoRA rank on the action expert (0: as released)")
    p.add_argument("--cond-mode", default="feat", choices=["feat", "maps", "both", "goal"],
                   help="the command into the timestep embeddings (feat), as maps on the future tokens, both, or as a "
                        "goal slot (the start frames with the target marked, an extra clean latent frame)")
    p.add_argument("--cameras", default=None, help="scripts/flexpi_cameras.py's JSON (--cond-mode maps / both)")
    p.add_argument("--raw-pinhole", action="store_true", help="the pinhole's rows count from the raw render's top")
    p.add_argument("--diff-weight", type=float, default=0.0, help="weight of the branch-pair difference loss (the "
                                                                    "futures' command-dependent part)")
    p.add_argument("--p-idm", type=float, default=0.0, help="share of samples with a nearly clean future (noise "
                                                              "< 0.3): the action expert learns to act on it")
    a = p.parse_args()

    from vlmrl.flexpi import cond, imagine
    from vlmrl.flexpi.runtime import FlexPi
    from vlmrl.flexpi.steer import GAIN
    from vlmrl.flexpi.runtime import limit_memory
    limit_memory()                                             # FLEXPI_MEM_GB / FLEXPI_MMAP on a shared machine
    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    if world > 1:
        import datetime

        import torch.distributed as dist
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60))
    log = print if rank == 0 else (lambda *x, **k: None)
    torch.manual_seed(a.seed + rank)
    rng = np.random.default_rng(a.seed + rank)
    fp = FlexPi(a.repo, a.ckpt, intrinsics=a.intrinsics, device=f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}")
    m = fp.model
    cond.enable_command_conditioning(m)
    if (a.rank > 0 or a.action_rank > 0) and not a.init:
        from flexpi.models.lora import LoRASpec, inject_lora
        lin = r"blocks\.\d+\.((self_attn|cross_attn)\.[qkvo]|ffn\.[02])"
        tm = {**({"video": lin} if a.rank > 0 else {}), **({"action": lin} if a.action_rank > 0 else {})}
        inject_lora(m, LoRASpec(rank=max(a.rank, a.action_rank), alpha=max(a.rank, a.action_rank), target_modules=tm),
                    seed=a.seed)
    if a.init:
        cond.load(m, a.init)
    m.requires_grad_(False)
    for n_, q in m.named_parameters():
        q.requires_grad_(n_.endswith(("lora_A", "lora_B")) or ".cmd_embed." in n_ or ".cmd_map_embed." in n_)
    m.to(fp.device)
    m.mot.train()
    params = [q for q in m.parameters() if q.requires_grad]
    if world > 1:
        for q in params:
            dist.broadcast(q.data, 0)
    is_emb = lambda n_: ".cmd_embed." in n_ or ".cmd_map_embed." in n_
    emb = [q for n_, q in m.named_parameters() if q.requires_grad and is_emb(n_)]
    rest = [q for n_, q in m.named_parameters() if q.requires_grad and not is_emb(n_)]
    log(f"trainable: embedding {sum(q.numel() for q in emb) / 1e6:.1f}M, adapters {sum(q.numel() for q in rest) / 1e6:.1f}M "
        f"on {world} GPU(s)", flush=True)

    act_mod = _load_script("flexpi_imagine_act")
    Windows = _load_script("flexpi_wm_train").Windows
    train_g, val_g = [], []
    for d in a.branches:                            # per directory: its last --holdout groups validate
        gs = act_mod.groups(glob.glob(os.path.join(d, "*.npz")))
        if a.overfit:
            train_g, val_g = train_g + gs[:a.overfit], val_g + gs[:a.overfit]
        else:
            train_g, val_g = train_g + gs[:len(gs) - a.holdout], val_g + gs[len(gs) - a.holdout:]
    ep_paths = sorted(p_ for d in a.episodes for p_ in glob.glob(os.path.join(d, "*.npz")))
    W = Windows(fp, [p_ for g in train_g for p_ in g] + ep_paths)
    V = Windows(fp, [p_ for g in val_g for p_ in g])
    enc_w, enc_v = Encoded(fp, W, a.cache), Encoded(fp, V, a.cache)
    by_file = {}
    for k, (i, f) in enumerate(W.index):
        by_file.setdefault(W.paths[i], []).append(k)
    groups0 = [[by_file[p_][0] for p_ in g if p_ in by_file] for g in train_g]    # each branch's window at frame 0
    groups0 = [g for g in groups0 if len(g) > 1]
    log(f"{len(W)} training windows ({len(groups0)} branch groups, {len(ep_paths)} episodes), validation "
        f"{len(val_g)} groups", flush=True)

    cams = cond.load_cameras(a.cameras) if a.cameras else None
    assert a.cond_mode == "feat" or cams, "--cond-mode maps / both / goal needs --cameras"

    cmd_cache: dict = {}

    def features(Wx, k):
        """A window's command (``cond.make_cmd``): the commanded moves where they were recorded (a branch's window
        from its start), the hand's realized displacement in hindsight otherwise (kept: maps and goal latents cost
        a composite each)."""
        key = (id(Wx), k)
        if key not in cmd_cache:
            if len(cmd_cache) > 20000:
                cmd_cache.clear()
            cmd_cache[key] = _features(Wx, k)
        return cmd_cache[key]

    def _features(Wx, k):
        i, f = Wx.index[k]
        d = Wx._episode(i)
        if "moves" in d and f == 0 and int(d["move_steps"][0]) > 0:
            c = cond.moves_command(fp, d["state"], d["frame_t"], d["moves"], d["move_steps"])
        else:
            c = cond.window_command(fp, d["state"], f0=f)
        return cond.make_cmd(fp, c[None], a.cond_mode, cams, [str(d["suite"])], d["state"][f][None],
                             upright_pinhole=not a.raw_pinhole, frames=[(d["agentview"][f], d["wrist"][f])])

    def cat_cmd(cs):
        return {key: (None if cs[0][key] is None else torch.cat([c[key] for c in cs])) for key in cs[0]}

    opt = torch.optim.AdamW([{"params": rest, "lr": a.lr}, {"params": emb, "lr": a.embed_lr}], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100))
    vgroups = []
    for g in val_g:
        ks = [k for k, (i, f) in enumerate(V.index) if f == 0 and V.paths[i] in g]
        if len(ks) > 1:
            vgroups.append(ks)

    global VIS_MIN
    VIS_MIN = a.vis_min

    def validate(levels=tuple(a.val_levels)):
        """Video loss with each held-out branch's own command vs the next branch's (same noise), per noise level."""
        m.mot.eval()
        res = {lv: ([], []) for lv in levels}
        with torch.no_grad():
            for j in range(rank, len(vgroups), world):
                ks = vgroups[j]
                for r, k in enumerate(ks):
                    s = enc_v(k)
                    own, other = features(V, k), features(V, ks[(r + 1) % len(ks)])
                    for lv in levels:
                        for c, acc in ((own, res[lv][0]), (other, res[lv][1])):
                            gen = torch.Generator().manual_seed(1000 * j + r)
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                acc.append(float(losses(fp, s, c, t_vis=lv, action=False, gen=gen)["video"]))
            idm = []                                   # the action expert acting on each branch's real future
            for j in range(rank, len(vgroups), world):
                ks = vgroups[j]
                inps = [enc_v(k) for k in ks]
                fut = {"v": torch.cat([i["input_latents"] for i in inps]), "d": torch.cat([i["dino_features"] for i in inps]),
                       "p": torch.cat([i["pointmap_raw"] for i in inps])}
                anc = {k_: v[:, :, 0:1] for k_, v in fut.items()}
                anc.update(context=torch.cat([i["context"] for i in inps]), cmask=torch.cat([i["context_mask"] for i in inps]),
                           cmd=cat_cmd([features(V, k) for k in ks]))
                ch = imagine.act(fp, anc, fut, 0.0, gen=torch.Generator().manual_seed(j))
                pred = (ch[:, :, :3].astype(np.float64) * GAIN).sum(1)
                real = np.stack([V._episode(V.index[k][0])["state"][8, :3] - V._episode(V.index[k][0])["state"][0, :3]
                                 for k in ks])
                idm += act_mod.own_closer(pred, real)
            res["idm_own_closer"] = (idm, idm)
        m.mot.train()
        out = {}
        for lv, (own, other) in res.items():
            if world > 1:
                parts = [None] * world
                dist.all_gather_object(parts, (own, other))
                own, other = sum((q[0] for q in parts), []), sum((q[1] for q in parts), [])
            own, other = np.array(own), np.array(other)
            if lv == "idm_own_closer":
                out[lv] = round(float(np.nanmean(own)), 3) if len(own) else None
            elif len(own):
                out[lv] = {"own": round(float(own.mean()), 5), "other": round(float(other.mean()), 5),
                           "rel_gap": round(float((other.mean() - own.mean()) / other.mean()), 4),
                           "own_lower": round(float(np.mean(own < other)), 3)}
        return out

    if rank == 0 and a.cond_mode != "feat" and vgroups:          # the command maps over the real future, to check
        from PIL import Image
        k = vgroups[0][0]
        i, f = V.index[k]
        d = V._episode(i)
        cm = features(V, k)
        maps = (cm["maps"][0].float().cpu() if cm["maps"] is not None else
                torch.zeros(2, 3, 28, 32))                             # [F, 3, h, w]
        rows = []
        for j, fr in enumerate((4, 8)):
            rgb = fp.inputs_from_frames(d["agentview"][f + fr], d["wrist"][f + fr], d["state"][f + fr],
                                        d["depth_agentview"][f + fr], d["depth_wrist"][f + fr])["image"][0].float()
            rgb = ((rgb.cpu() + 1) * 127.5).permute(1, 2, 0).numpy()
            heat = torch.nn.functional.interpolate(maps[j:j + 1], size=rgb.shape[:2], mode="nearest")[0]
            heat = heat.permute(1, 2, 0).numpy() * 255
            rows.append(np.clip(0.6 * rgb + 0.8 * heat, 0, 255).astype(np.uint8))
        Image.fromarray(np.concatenate(rows, 1)).save(os.path.splitext(a.out)[0] + "_mapcheck.png")
    log("val before", validate(), flush=True)
    t0, hist = time.time(), []
    for step in range(1, a.steps + 1):
        opt.zero_grad(set_to_none=True)
        if groups0 and rng.random() < a.p_branch:
            g = groups0[int(rng.integers(len(groups0)))]
            ks = [g[int(i)] for i in rng.permutation(len(g))][:a.accum]
        else:
            ks = [int(rng.integers(len(W))) for _ in range(a.accum)]
        tot = {}
        if a.diff_weight > 0 and len(ks) > 1 and all(W.index[k][1] == 0 for k in ks):
            # branch pairs from the same state, the same noise: also fit the difference of their futures (what the
            # command decides) -- the shared part, predictable from the observation alone, cancels
            for k1, k2 in zip(ks[0::2], ks[1::2]):
                i1, i2 = enc_w(k1), enc_w(k2)
                drawn = draw(fp, i1, shift=a.shift)
                p1, p2 = {}, {}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    l1 = losses(fp, i1, features(W, k1), drawn=drawn, preds=p1,
                                action=a.action_weight > 0)
                    l2 = losses(fp, i2, features(W, k2), drawn=drawn, preds=p2,
                                action=a.action_weight > 0)
                diff = sum(F.mse_loss(p1[q][0] - p2[q][0], p1[q][1] - p2[q][1]) for q in ("v", "d", "p"))
                for l_ in (l1, l2):
                    if "action" in l_:
                        l_["action"] = l_["action"] * a.action_weight
                loss = (sum(l1.values()) + sum(l2.values()) + 2 * a.diff_weight * diff) / len(ks)
                loss.backward()
                for kk, v in list(l1.items()) + list(l2.items()) + [("diff", diff)]:
                    tot.setdefault(kk, []).append(float(v))
            ks = ks[2 * (len(ks) // 2):]                  # an odd one out trains alone
        for k in ks:
            c = None if rng.random() < a.p_uncond else features(W, k)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ls = losses(fp, enc_w(k), c, shift=a.shift, action=a.action_weight > 0, idm=bool(rng.random() < a.p_idm))
            if "action" in ls:
                ls["action"] = ls["action"] * a.action_weight
            loss = sum(ls.values()) / len(ks)
            if loss.requires_grad:                          # an unconditioned sample trains nothing without adapters
                loss.backward()
            for kk, v in ls.items():
                tot.setdefault(kk, []).append(float(v))
        if world > 1:
            for q in params:
                if q.grad is None:
                    q.grad = torch.zeros_like(q)
                dist.all_reduce(q.grad)
                q.grad /= world
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step()
        sched.step()
        tot["gnorm"] = [gn]
        hist.append(tot)
        if step % 25 == 0:
            keys = sorted({k for h in hist[-25:] for k in h})
            log(f"step {step} {time.time() - t0:.0f}s " + " ".join(
                f"{k} {np.mean([x for h in hist[-25:] for x in h.get(k, [])]):.4f}" for k in keys), flush=True)
        if step % a.val_every == 0 or step == a.steps:
            log(f"val step {step}", validate(), flush=True)
        if (step % a.save_every == 0 or step == a.steps) and rank == 0:
            cond.save(m, a.out, step=step, args=vars(a))
            if a.keep:
                import shutil
                shutil.copyfile(a.out, os.path.splitext(a.out)[0] + f"_s{step}.pt")
            log(f"saved {a.out} at step {step}", flush=True)


if __name__ == "__main__":
    main()
