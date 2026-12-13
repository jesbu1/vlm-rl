"""Does Flex-π imagine the future of *given* moves? Open-loop prediction and responsiveness, against the simulator.

Runs in Flex-π's environment with this repo on PYTHONPATH. From LIBERO start states (after a random number of Flex-π
policy steps), two different commanded moves A and B are executed in the simulator as one 32-step steered chunk each
(the ground truth: 9 frames at stride 4, the hand path). Flex-π then imagines the same 32 steps from the start state:

* ``free``: its own joint generation (no command);
* ``given``: the action stream held clean at the executed chunk (its visual streams never attend to actions, so this
  must equal what it imagines for the other chunk; reported as the max pixel difference between the two);
* ``steer``: the action stream projected onto the command during joint generation (the video stays its own);
* ``guide``: additionally, gradient steps on the visual latents so the co-generated chunk meets the command.

Per mode and move: PSNR of the imagined agentview / wrist views against the ground truth of the same move and of the
other move (responsive imagination is closer to its own move's ground truth), and the end-effector readout
(``--readout``, a small CNN trained by ``train-readout`` on dataset composites) of the last imagined frame against
both moves' true final hand position.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch


def _fp(a, load_model=True):
    from vlmrl.flexpi.runtime import FlexPi
    return FlexPi(a.repo, a.ckpt, intrinsics=a.intrinsics, steps=a.steps, seed=a.seed, load_model=load_model,
                  adapter=getattr(a, "adapter", None) if load_model else None,
                  device="cuda" if load_model else "cpu")


def psnr(x, y):
    m = np.mean((x.astype(np.float32) - y.astype(np.float32)) ** 2)
    return float(10 * np.log10(255.0 ** 2 / max(m, 1e-6)))


def composite(fp, inp) -> np.ndarray:
    """The model-input composite of an observation as uint8 [448, 512, 3]."""
    x = inp["image"][0].float().clamp(-1, 1)
    return ((x + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()


class Readout(torch.nn.Module):
    """End-effector xyz (m) from a 224x256 composite (a ResNet-18 regressor)."""

    def __init__(self):
        super().__init__()
        import torchvision
        self.net = torchvision.models.resnet18(weights=None, num_classes=3)
        self.register_buffer("mean", torch.zeros(3))
        self.register_buffer("std", torch.ones(3))

    def forward(self, img_u8: torch.Tensor) -> torch.Tensor:        # [B, 448, 512, 3] uint8
        x = img_u8.permute(0, 3, 1, 2).float() / 127.5 - 1
        x = torch.nn.functional.interpolate(x, size=(224, 256), mode="bilinear", antialias=True, align_corners=False)
        return self.net(x) * self.std + self.mean


def cmd_train_readout(a):
    """Train the end-effector readout on dataset composites (every ``--stride``-th frame of ``--episodes`` episodes
    per suite)."""
    from vlmrl.flexpi import data as D
    fp = _fp(a, load_model=False)
    X, Y = [], []
    for suite in a.suites:
        n = len(D.meta(a.data, suite)["episodes"])
        for ep in np.linspace(0, n - 1, a.episodes).astype(int):
            e = D.episode(a.data, suite, int(ep))
            for t in range(0, len(e["state"]), a.stride):
                inp = fp.inputs_from_frames(e["rgb"]["cam_high"][t], e["rgb"]["cam_left_wrist"][t], e["state"][t],
                                            e["depth"]["cam_high"][t], e["depth"]["cam_left_wrist"][t])
                X.append(composite(fp, inp))
                Y.append(e["state"][t, :3])
        print(suite, len(X), flush=True)
    X, Y = torch.as_tensor(np.stack(X)), torch.as_tensor(np.stack(Y))
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
    nv = len(X) // 10
    va, tr = perm[:nv], perm[nv:]
    del fp
    torch.cuda.empty_cache()
    model = Readout().cuda()
    model.mean.copy_(Y[tr].mean(0)), model.std.copy_(Y[tr].std(0))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = a.epochs * (len(tr) // 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    for it in range(steps):
        idx = tr[torch.randint(len(tr), (64,))]
        loss = ((model(X[idx].cuda()) - Y[idx].cuda()) ** 2).sum(1).mean()
        opt.zero_grad(), loss.backward(), opt.step(), sched.step()
        if it % 500 == 0 or it == steps - 1:
            model.eval()
            with torch.no_grad():
                err = torch.cat([(model(X[va[i:i + 128]].cuda()) - Y[va[i:i + 128]].cuda()).norm(dim=1).cpu()
                                 for i in range(0, nv, 128)])
            model.train()
            print(f"it {it} loss {loss.item():.5f} val error median {100 * err.median():.2f} cm "
                  f"p90 {100 * err.quantile(0.9):.2f} cm", flush=True)
    torch.save(model.state_dict(), a.readout)


def _gt_chunk(env, state, chunk, stride=4):
    """Execute a chunk from ``state``; return the 9 frames (composites at stride 4, as the model sees them would need
    the runtime; here the raw obs) and the hand path."""
    from vlmrl.flexpi.libero_sim import eef, restore
    obs = restore(env, state)
    obs_list, path = [obs], [eef(obs)]
    for t, u in enumerate(chunk):
        obs, _, _, _ = env.step(np.asarray(u, np.float64).tolist())
        path.append(eef(obs))
        if (t + 1) % stride == 0:
            obs_list.append(obs)
    return obs_list, np.stack(path)


def cmd_probe(a):
    from vlmrl.flexpi.libero_sim import Mover, eef, libero_task, settle
    from vlmrl.flexpi.runtime import split_views
    from vlmrl.flexpi.steer import Steer
    fp = _fp(a)
    readout = None
    if a.readout:
        readout = Readout().cuda().eval()
        readout.load_state_dict(torch.load(a.readout, map_location="cuda"))
    rng = np.random.default_rng(a.seed)
    H = fp.horizon
    for suite in a.suites:
        for task_id in a.tasks:
            env, text, inits = libero_task(suite, task_id, a.seed)
            prompt = fp.prompt(text)
            for k in range(a.states):
                env.reset()
                obs = settle(env, env.set_init_state(inits[k % len(inits)]), 30)
                pol = Mover(env, text, "policy", fp)
                obs, _ = pol.policy_steps(obs, int(rng.integers(0, a.warm + 1)))
                state = env.get_sim_state()
                inp = fp.inputs_from_libero(obs, env)
                grip = 1.0 if obs["robot0_gripper_qpos"][0] < 0.035 else -1.0
                dA = rng.normal(size=3)
                dA = dA / np.linalg.norm(dA) * rng.uniform(0.06, 0.12)
                dB = rng.normal(size=3)
                dB -= max(0.0, dB @ dA / (dA @ dA) + 0.5) * dA            # at least ~120 degrees from A
                dB = dB / np.linalg.norm(dB) * rng.uniform(0.06, 0.12)
                moves = {"A": dA, "B": dB}
                gt, chunks = {}, {}
                for name, d in moves.items():
                    chunks[name] = fp.chunks([inp], [prompt], Steer(disp=d[None], n=np.array([H]), grip=np.array([grip])))[0]
                    obs_list, path = _gt_chunk(env, state, chunks[name])
                    gt[name] = {"frames": np.stack([composite(fp, fp.inputs_from_libero(o, env)) for o in obs_list]),
                                "path": path}
                recs, frames = [], {}
                for mode in ("free", "given", "steer", "guide"):
                    for name, d in moves.items():
                        if mode == "free" and name == "B":
                            continue
                        fp.gen.manual_seed(1000 + k)                        # same noise for every mode and move
                        kw = {}
                        st = Steer(disp=d[None], n=np.array([H]), grip=np.array([grip]), guide_iters=a.guide_iters)
                        if mode == "given":
                            kw = {"given_action": chunks[name][None]}
                        elif mode == "steer":
                            kw = {"steer": st}
                        elif mode == "guide":
                            kw = {"steer": st, "guide_visual": True}
                        out = fp.imagine([inp], [prompt], **kw)
                        fr = out["frames"][0]
                        rec = {"mode": mode, "move": name, "sec": out["sec"]}
                        for ref in moves:
                            g = gt[ref]["frames"]
                            n = min(len(g), len(fr))
                            for view in ("agentview", "wrist"):
                                rec[f"psnr_{view}_{ref}"] = float(np.mean([psnr(split_views(fr[i])[view], split_views(g[i])[view])
                                                                           for i in range(1, n)]))
                                rec[f"psnr_last_{view}_{ref}"] = psnr(split_views(fr[n - 1])[view], split_views(g[n - 1])[view])
                        if readout is not None:
                            with torch.no_grad():
                                p = readout(torch.as_tensor(fr[-1:]).cuda())[0].cpu().numpy()
                                p0 = readout(torch.as_tensor(gt["A"]["frames"][:1]).cuda())[0].cpu().numpy()
                            for ref in moves:
                                rec[f"ee_err_{ref}"] = float(np.linalg.norm(p - gt[ref]["path"][-1]))
                            rec["ee_disp_cos"] = float((p - p0) @ moves[name] / (np.linalg.norm(p - p0) * np.linalg.norm(moves[name]) + 1e-9))
                        rec["_frames"] = fr
                        frames[(mode, name)] = fr
                        recs.append(rec)
                given = [r["_frames"] for r in recs if r["mode"] == "given"]
                diff = float(np.abs(given[0].astype(int) - given[1].astype(int)).max()) if len(given) == 2 else None
                if readout is not None:
                    with torch.no_grad():
                        gt_ro = {n: float(np.linalg.norm(readout(torch.as_tensor(gt[n]["frames"][-1:]).cuda())[0].cpu().numpy()
                                                         - gt[n]["path"][-1])) for n in moves}
                else:
                    gt_ro = None
                for r in recs:
                    r.pop("_frames")
                    r.update({"suite": suite, "task": task_id, "state": k, "given_maxdiff": diff, "readout_gt_err": gt_ro,
                              "dist_A": float(np.linalg.norm(dA)), "dist_B": float(np.linalg.norm(dB)),
                              "real_disp_A": (gt["A"]["path"][-1] - gt["A"]["path"][0]).tolist(),
                              "real_disp_B": (gt["B"]["path"][-1] - gt["B"]["path"][0]).tolist(),
                              "psnr_gtA_vs_gtB_agentview": psnr(split_views(gt["A"]["frames"][-1])["agentview"],
                                                                split_views(gt["B"]["frames"][-1])["agentview"])})
                    with open(a.out, "a") as f:
                        f.write(json.dumps(r) + "\n")
                    print(json.dumps(r), flush=True)
                if a.save_frames:
                    np.savez_compressed(f"{a.save_frames}_{suite}_{task_id}_{k}.npz", gtA=gt["A"]["frames"], gtB=gt["B"]["frames"],
                                        pathA=gt["A"]["path"], pathB=gt["B"]["path"], dA=dA, dB=dB,
                                        **{f"im_{m}_{n}": f for (m, n), f in frames.items()})
            env.close()


def cmd_readout_eval(a):
    """The end-effector readout on frames saved by ``probe --save-frames``: where the last frame of each real and
    imagined future puts the hand, against both moves' true final hand positions."""
    import glob
    readout = Readout().cuda().eval()
    readout.load_state_dict(torch.load(a.readout, map_location="cuda"))
    ro = lambda f: readout(torch.as_tensor(f[None]).cuda())[0].detach().cpu().numpy()
    rows = []
    for path in sorted(glob.glob(a.frames)):
        d = np.load(path)
        end = {"A": d["pathA"][-1], "B": d["pathB"][-1]}
        with torch.no_grad():
            rows.append({"src": "real", "move": "A", "p": ro(d["gtA"][-1])})
            rows.append({"src": "real", "move": "B", "p": ro(d["gtB"][-1])})
            for k in d.files:
                if k.startswith("im_"):
                    _, mode, move = k.split("_")
                    rows.append({"src": mode, "move": move, "p": ro(d[k][-1])})
        for r in rows:
            if "own" not in r:
                other = "B" if r["move"] == "A" else "A"
                r["own"] = float(np.linalg.norm(r["p"] - end[r["move"]]))
                r["other"] = float(np.linalg.norm(r["p"] - end[other]))
    for src in dict.fromkeys(r["src"] for r in rows):
        rs = [r for r in rows if r["src"] == src]
        own, oth = np.array([r["own"] for r in rs]), np.array([r["other"] for r in rs])
        print(f"{src:6s} n={len(rs):3d} hand error vs own move {100 * np.median(own):.1f} cm, vs the other move "
              f"{100 * np.median(oth):.1f} cm (medians); own closer {np.mean(own < oth):.2f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("train-readout", "probe"):
        s = sub.add_parser(name)
        s.add_argument("--repo", required=True)
        s.add_argument("--ckpt", required=True)
        s.add_argument("--intrinsics", required=True)
        s.add_argument("--steps", type=int, default=4)
        s.add_argument("--seed", type=int, default=0)
        s.add_argument("--readout", default=None, help="end-effector readout weights (written by train-readout)")
        s.add_argument("--adapter", default=None, help="LoRA adapters of the action-conditioned world model "
                                                         "(scripts/flexpi_wm_train.py): `given` then shows it the chunk")
        s.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_goal"])
    t = sub.choices["train-readout"]
    t.add_argument("--data", required=True, help="the flex-pi/libero_mujoco3.3.2_depth download")
    t.add_argument("--episodes", type=int, default=40)
    t.add_argument("--stride", type=int, default=6)
    t.add_argument("--epochs", type=int, default=8)
    q = sub.choices["probe"]
    q.add_argument("--out", required=True)
    q.add_argument("--tasks", type=int, nargs="+", default=[0, 1])
    q.add_argument("--states", type=int, default=3)
    q.add_argument("--warm", type=int, default=60)
    q.add_argument("--guide-iters", type=int, default=3)
    q.add_argument("--save-frames", default=None)
    e = sub.add_parser("readout-eval")
    e.add_argument("--readout", required=True)
    e.add_argument("--frames", required=True, help="glob of the npz files written by probe --save-frames")
    a = p.parse_args()
    if a.cmd == "readout-eval":
        return cmd_readout_eval(a)
    from vlmrl.flexpi.runtime import add_paths
    add_paths(a.repo)
    {"train-readout": cmd_train_readout, "probe": cmd_probe}[a.cmd](a)


if __name__ == "__main__":
    main()
