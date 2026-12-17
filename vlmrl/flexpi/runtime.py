"""Flex-π's LIBERO checkpoint behind a small API: observations in, (steered) LIBERO action chunks out.

Runs in Flex-π's own environment (its repo at ``repo``; LIBERO on the path for simulator observations). The model is
built exactly as its LIBERO eval builds it (``experiments/libero/eval_libero_single.py``: the run's saved config,
dataset statistics, camera intrinsics, the T-shape 448x512 composite of agentview and wrist cameras plus their depth),
and its action-only path is re-implemented around the KV cache so a chunk's denoising can be steered
(``vlmrl.flexpi.steer``) and batched (several chunks per observation, several observations per call).

    fp = FlexPi(repo="~/flex-pi", ckpt=".../step_010860.pt")
    inp = fp.inputs_from_libero(obs, env)                       # or fp.inputs_from_frames(...) for dataset frames
    chunks = fp.chunks([inp], ["put the bowl on the plate"], Steer(disp=[[0.05, 0, 0]], n=[8], grip=[-1.0]))
"""
from __future__ import annotations

import importlib
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from vlmrl.flexpi.steer import ActionCodec, Steer, sample_chunks

PRESET = "libero_unified_flex_2cam224_32d_rotvec_1e-4"


def add_paths(repo: str, libero_root: str | None = None):
    """Put Flex-π (its ``src``, its LIBERO evaluation helpers) and a LIBERO tree (default: its submodule; e.g. a
    LIBERO-PRO checkout for perturbed suites) on ``sys.path``."""
    repo = os.path.abspath(os.path.expanduser(repo))
    libero = os.path.abspath(os.path.expanduser(libero_root)) if libero_root else os.path.join(repo, "third_party", "LIBERO")
    for p in (os.path.join(repo, "experiments", "libero"), libero, os.path.join(repo, "src"), repo):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.pop("LIBERO_CONFIG_PATH", None)
    from flexpi.utils.libero_setup import prepare_libero
    prepare_libero(verbose=False)                # bind LIBERO's data dirs to the tree on the path
    return repo


def limit_memory():
    """For a shared machine: ``FLEXPI_MEM_GB`` caps this process's GPU memory (it fails instead of crowding out the
    others); ``FLEXPI_MMAP=1`` memory-maps large checkpoint files instead of reading them into RAM."""
    if os.environ.get("FLEXPI_MEM_GB") and torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(os.environ["FLEXPI_MEM_GB"]) * 2 ** 30 / total))
    if os.environ.get("FLEXPI_MMAP") == "1" and not getattr(torch.load, "_mmap", False):
        load = torch.load

        def mmap_load(f, *args, **kw):
            if isinstance(f, (str, os.PathLike)) and os.path.getsize(f) > 2 ** 30:
                kw.setdefault("mmap", True)
            return load(f, *args, **kw)
        mmap_load._mmap = True
        torch.load = mmap_load


class _CastLinear(torch.nn.Linear):
    """A Linear in its own dtype, returning its input's."""

    def forward(self, x):
        return super().forward(x.to(self.weight.dtype)).to(x.dtype)


def enable_action_conditioning(model):
    """Two ways for the visual streams to read the actions, both on whenever ``model.act_cond`` is true (the released
    checkpoint has neither; a LoRA fine-tune, ``scripts/flexpi_wm_train.py``, teaches it to use the actions it is
    given, clean, at timestep 0):

    * the future (non-first-frame) video, DINO and pointmap tokens attend to the action block of the joint attention
      mask (Flex-π's own mask never lets a visual token see an action);
    * Wan's own action-conditioned video path: each future latent frame's video tokens cross-attend to its group of
      the given normalized actions (``gt_action=`` of ``_predict_joint_noise_unified_impl``), embedded by a new
      ``video_expert.action_embedding`` (trained with the adapters)."""
    if getattr(model, "_act_cond_patched", False):
        return model
    build = model._build_mot_attention_mask_unified

    def patched(Sv, Sa, Sd, Sp, tpf, dtpf, ptpf, device):
        mask = build(Sv, Sa, Sd, Sp, tpf, dtpf, ptpf, device)
        if not getattr(model, "act_cond", False):
            return mask
        mask = mask.clone()
        a0 = Sv + Sd + Sp
        for lo, hi in ((tpf, Sv), (Sv + dtpf, Sv + Sd), (Sv + Sd + ptpf, a0)):
            if hi > lo:
                mask[..., lo:hi, a0:a0 + Sa] = True
        return mask

    ve = model.video_expert
    if not hasattr(ve, "action_embedding"):
        dim = int(model.action_expert.action_dim)
        lin = _CastLinear(dim, int(ve.hidden_dim))
        with torch.no_grad():
            lin.weight.mul_(0.1)
            lin.bias.zero_()
        ve.action_embedding = lin.to(next(ve.parameters()).device)
        ve.action_dim, ve.action_group_causal_mask_mode = dim, "causal"
    ve.action_conditioned = False
    impl = model._predict_joint_noise_unified_impl

    def conditioned(*args, gt_action=None, **kw):
        on = bool(getattr(model, "act_cond", False)) and gt_action is not None
        ve.action_conditioned = on
        try:
            return impl(*args, gt_action=gt_action if on else None, **kw)
        finally:
            ve.action_conditioned = False

    model._build_mot_attention_mask_unified = patched
    model._predict_joint_noise_unified_impl = conditioned
    model.act_cond, model._act_cond_patched = False, True
    return model


@dataclass
class Prefill:
    """The cached first-frame streams of a batch of observations: what every denoising step attends to."""
    cache: list
    context: torch.Tensor
    context_mask: torch.Tensor
    mask: torch.Tensor
    video_seq_len: int

    def repeat(self, k: int) -> "Prefill":
        r = lambda t: t.repeat_interleave(k, 0)
        return Prefill([{n: r(t) for n, t in c.items()} for c in self.cache], r(self.context), r(self.context_mask),
                       self.mask, self.video_seq_len)


class FlexPi:
    def __init__(self, repo: str, ckpt: str, stats: str | None = None, intrinsics: str | None = None,
                 device: str = "cuda", steps: int = 4, seed: int = 0, libero_root: str | None = None,
                 offload_text: bool = True, load_model: bool = True, adapter: str | None = None):
        """``ckpt``: ``<run>/checkpoints/weights/step_N.pt`` (``config.yaml`` and ``dataset_stats.json`` beside the
        run); ``intrinsics``: a LIBERO suite's ``meta/camera_intrinsics.json`` (the four suites share cameras).
        ``load_model=False``: only the input pipeline and action codec (composites, proprio, no GPU model).
        ``adapter``: LoRA adapters from ``scripts/flexpi_wm_train.py`` (the action-conditioned world model)."""
        self.repo = add_paths(repo, libero_root)
        from hydra import compose, initialize_config_dir
        from hydra.utils import instantiate
        run = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(ckpt))))
        stats = stats or os.path.join(run, "dataset_stats.json")
        assert intrinsics, "FlexPi needs intrinsics= (a LIBERO suite's meta/camera_intrinsics.json)"
        with initialize_config_dir(config_dir=os.path.join(self.repo, "configs"), version_base="1.3"):
            cfg = compose("sim_libero", overrides=[f"task={PRESET}", f"ckpt={ckpt}", f"EVALUATION.dataset_stats_path={stats}",
                                                   f"+EVALUATION.camera_intrinsics_path={intrinsics}",
                                                   "EVALUATION.output_dir=/tmp/flexpi_eval"])
        E = self.E = importlib.import_module("experiments.libero.eval_libero_single")
        cfg = E._maybe_swap_eval_cfg_with_saved(cfg)
        self.cfg, self.device, self.steps = cfg, device, steps
        self.processor = instantiate(cfg.data.train.processor).eval()
        self.processor.set_normalizer_from_stats(E.load_dataset_stats_from_json(str(stats)))
        self.model = model = None
        if load_model:
            # built on the CPU and moved, so umT5-XXL (~11 GB, prompts only) can stay there: peak GPU memory ~14 GB
            model = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cpu" if offload_text else device)
            E._load_model_checkpoint(model, str(ckpt))
            model.offload_text_encoder = bool(offload_text)
            self.model = model.to(device).eval().requires_grad_(False)
            model.device = torch.device(device)
            model.prepare_for_inference(torch_compile=False)
            pad, _ = E.resolve_action_dim_mask(self.processor, model, cfg, None)
            model.set_action_dim_mask(pad)
            model.set_camera_intrinsics(E._load_eval_camera_intrinsics(cfg).to(device))
            enable_action_conditioning(model)
            if adapter:
                from flexpi.models.lora import load_adapter
                load_adapter(model, adapter)
                model.to(device)
                model.requires_grad_(False)
        self.horizon = int(cfg.data.train.num_frames) - 1
        self.H, self.W = (int(v) for v in cfg.data.train.video_size)
        self.depth_hw = E._per_cam_depth_target_hw(cfg)
        self.codec = self._codec()
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        self._text: dict[str, tuple] = {}               # prompt -> its (cached) text embedding
        self.action_conditioned = bool(adapter)
        self.timings: dict[str, float] = {}

    # ------------------------------------------------------------------ actions <-> model space
    def _codec(self) -> ActionCodec:
        D = int(self.cfg.data.train.processor.action_output_dim)
        zero = self.E._denormalize_action(torch.zeros(1, 1, D), self.processor)[0, 0]
        one = self.E._denormalize_action(torch.ones(1, 1, D), self.processor)[0, 0]
        ids = list(self.cfg.data.train.processor.action_state_merger.used_action_channel_ids)
        return ActionCodec(mean=np.asarray(zero, np.float32), std=np.asarray(one - zero, np.float32), channels=ids)

    def to_env(self, z: torch.Tensor, binarize: bool = True) -> np.ndarray:
        a = self.codec.to_env(z).cpu().numpy()
        if binarize:
            a[..., 6] = np.where(a[..., 6] >= 0, 1.0, -1.0)
        return a

    # ------------------------------------------------------------------ observations -> model inputs
    def inputs_from_libero(self, obs: dict, env) -> dict:
        """Model inputs from a LIBERO observation (``OffScreenRenderEnv(camera_depths=True)``)."""
        E = self.E
        obs = clip_depth(obs)
        x, proprio, imgs, per_cam = E._obs_to_model_input(obs, cfg=self.cfg, processor=self.processor, width=self.W,
                                                          height=self.H, device=self.device, dtype=torch.bfloat16)
        depth = E._extract_per_cam_depth_for_model(obs=obs, env=env, target_hw=self.depth_hw, device=self.device)
        return {"image": x, "proprio": proprio, "per_cam": per_cam, "per_cam_depth": depth, "frames": imgs}

    def inputs_from_frames(self, agent: np.ndarray, wrist: np.ndarray, state: np.ndarray, agent_depth_mm: np.ndarray,
                           wrist_depth_mm: np.ndarray) -> dict:
        """Model inputs from dataset frames (RGB uint8 and depth uint16 mm, already in the dataset's orientation, i.e.
        LIBERO's renders rotated 180 degrees) and the 8-D state (eef xyz, axis-angle, two finger joints)."""
        E = self.E
        fake = {"agentview_image": np.ascontiguousarray(agent[::-1, ::-1]),
                "robot0_eye_in_hand_image": np.ascontiguousarray(wrist[::-1, ::-1]),
                "robot0_eef_pos": np.zeros(3), "robot0_eef_quat": np.array([0, 0, 0, 1.0]), "robot0_gripper_qpos": np.zeros(2)}
        x, _, imgs, per_cam = E._obs_to_model_input(fake, cfg=self.cfg, processor=self.processor, width=self.W,
                                                    height=self.H, device=self.device, dtype=torch.bfloat16)
        proprio = E._normalize_proprio(np.asarray(state, np.float32), self.processor)
        g = lambda a, hw: E._depth_to_grid(np.asarray(a), hw).to(self.device).reshape(1, 1, *hw)
        ch = g(agent_depth_mm, self.depth_hw["image"])
        cl = g(wrist_depth_mm, self.depth_hw["wrist_image"])
        depth = {"cam_high": ch, "cam_left_wrist": cl, "cam_right_wrist": torch.zeros_like(cl)}
        return {"image": x, "proprio": proprio, "per_cam": per_cam, "per_cam_depth": depth, "frames": imgs}

    def prompt(self, instruction: str) -> str:
        return self.E.DEFAULT_PROMPT.format(task=instruction)

    @torch.no_grad()
    def encode_text(self, prompt: str):
        if prompt not in self._text:
            ctx, mask = self.model.encode_prompt(prompt)        # the mask stays on the CPU when umT5 is offloaded
            self._text[prompt] = (ctx.to(self.device), mask.to(self.device))
        return self._text[prompt]

    # ------------------------------------------------------------------ the action-only path, steerable
    @torch.no_grad()
    def _prefill_batch(self, inputs: Sequence[dict], prompts: Sequence[str]) -> Prefill:
        """``FlexPi._base_infer_action`` up to the denoising loop (all three streams present, eager path), for a batch
        of observations at once."""
        m, dev, bf = self.model, self.device, torch.bfloat16
        B = len(inputs)
        cat = lambda xs: torch.cat([x.to(dev) for x in xs], 0)
        img = cat([i["image"] for i in inputs]).to(bf)
        per_cam = {k: cat([i["per_cam"][k] for i in inputs]) for k in inputs[0]["per_cam"]}
        depth = {k: cat([i["per_cam_depth"][k] for i in inputs]) for k in inputs[0]["per_cam_depth"]}
        ff = m.vae.encode([img[b].unsqueeze(1) for b in range(B)], device=dev, tiled=False)    # [B, C, 1, h, w]
        ff = torch.stack(list(ff)) if isinstance(ff, (list, tuple)) else ff
        texts = [self.encode_text(p) for p in prompts]
        context, cmask = torch.cat([t[0] for t in texts], 0), torch.cat([t[1] for t in texts], 0)
        context, cmask = m._append_proprio_to_context(context=context, context_mask=cmask,
                                                      proprio=cat([i["proprio"] for i in inputs]).to(bf))
        fuse = bool(getattr(m.video_expert, "fuse_vae_embedding_in_latents", False))
        video_pre = m.video_expert.pre_dit(x=ff, timestep=torch.zeros((B,), dtype=ff.dtype, device=dev),
                                           context=context, context_mask=cmask, action=None, fuse_vae_embedding_in_latents=fuse)
        dino = m._encode_first_frame_dino(input_image=img, per_cam=per_cam)
        dtpf = dino.shape[1]
        dino_t = m._build_stream_t_mod(torch.zeros(B, dtpf, device=dev, dtype=bf), dtpf, B)
        dino_f = m._compute_dino_freqs(1, video_pre["tokens"].device)
        pt_raw = m._encode_first_frame_pointmap_raw(tiled=False, per_cam_depth=depth)
        pt, ptpf, pt_meta = m._embed_pointmap(pt_raw)
        pt_t = m._build_stream_t_mod(torch.zeros(B, ptpf, device=dev, dtype=bf), ptpf, B)
        pt_f = m._compute_pointmap_freqs(1, video_pre["tokens"].device, pt_meta=pt_meta)
        tok, freqs, t_mod, mctx = m._merge_aux_into_video_stream(video_pre, dino, dino_t, dino_f, pt, pt_t, pt_f)
        Sv = video_pre["tokens"].shape[1]
        vlen = Sv + dtpf + ptpf
        total = vlen + self.horizon
        mask = torch.ones((total, total), dtype=torch.bool, device=dev)
        mask[:vlen, vlen:] = False
        sub_lens, sub_masks = m._build_video_hbridge_self_masks_unified(
            video_seq_len=Sv, dino_seq_len=dtpf, pointmap_seq_len=ptpf, video_tokens_per_frame=Sv,
            dino_tokens_per_frame=dtpf, pointmap_tokens_per_frame=ptpf, device=dev)
        cache = m.mot.prefill_video_cache(video_tokens=tok, video_freqs=freqs, video_t_mod=t_mod,
                                          video_context_payload={"context": video_pre["context"], "mask": mctx},
                                          video_attention_mask=mask[:vlen, :vlen], video_sub_stream_lens=sub_lens,
                                          video_sub_stream_self_masks=sub_masks)
        return Prefill(cache, context, cmask, mask, vlen)

    def prefill(self, inputs: Sequence[dict], prompts: Sequence[str]) -> Prefill:
        t0 = time.time()
        out = self._prefill_batch(inputs, prompts)
        self.timings["prefill"] = time.time() - t0
        return out

    def velocity(self, pre: Prefill, x: torch.Tensor, s: float) -> torch.Tensor:
        """The action expert's velocity for noisy chunks ``x`` [B, H, D] at noise level ``s`` (autograd-safe)."""
        t = torch.full((x.shape[0],), s * self.model.infer_action_scheduler.num_train_timesteps, device=self.device,
                       dtype=torch.bfloat16)
        v = self.model._predict_action_grad_safe(latents_action=x.to(torch.bfloat16), timestep_action=t,
                                                  context=pre.context, context_mask=pre.context_mask,
                                                  video_kv_cache=pre.cache, attention_mask=pre.mask,
                                                  video_seq_len=pre.video_seq_len)
        return v

    def sigmas(self, steps: int | None = None) -> list[float]:
        ts, _ = self.model.infer_action_scheduler.build_inference_schedule(steps or self.steps, device="cpu",
                                                                           dtype=torch.float32)
        n = self.model.infer_action_scheduler.num_train_timesteps
        return [float(t) / n for t in ts] + [0.0]

    def chunks(self, inputs: Sequence[dict] | Prefill, prompts: Sequence[str] | None = None, steer: Steer | None = None,
               samples: int = 1, steps: int | None = None, binarize: bool = True, max_batch: int = 16) -> np.ndarray:
        """Env-action chunks [len(inputs) * samples, H, 7] (observation-major), steered by ``steer`` (its arrays have
        one row per output chunk) or Flex-π's own (``steer=None``); at most ``max_batch`` observations per forward."""
        if not isinstance(inputs, Prefill) and samples == 1 and len(inputs) > max_batch:
            out = []
            for i in range(0, len(inputs), max_batch):
                sub = None if steer is None else steer.rows(slice(i, i + max_batch))
                out.append(self.chunks(inputs[i:i + max_batch], prompts[i:i + max_batch], sub, 1, steps, binarize))
            return np.concatenate(out)
        pre = inputs if isinstance(inputs, Prefill) else self.prefill(inputs, prompts)
        if samples > 1:
            pre = pre.repeat(samples)
        B = pre.context.shape[0]
        noise = torch.randn((B, self.horizon, self.model.action_expert.action_dim), generator=self.gen)
        noise = self.model._zero_padded_action(noise.to(self.device, torch.bfloat16))
        t0 = time.time()
        z = sample_chunks(lambda x, s: self.velocity(pre, x, s), self.codec, noise, self.sigmas(steps), steer)
        self.timings["denoise"] = time.time() - t0
        return self.to_env(z, binarize)

    # ------------------------------------------------------------------ joint generation (imagination)
    @torch.no_grad()
    def _anchors_one(self, inp: dict, prompt: str) -> dict:
        m = self.model
        img = inp["image"].to(self.device, torch.bfloat16)
        per_cam = {k: (v if v.ndim == 5 else v.unsqueeze(2)).to(self.device, torch.bfloat16)
                   for k, v in inp["per_cam"].items()}
        context, cmask = self.encode_text(prompt)
        context, cmask = m._append_proprio_to_context(context=context, context_mask=cmask,
                                                      proprio=inp["proprio"].to(self.device, torch.bfloat16))
        return {"v": m._encode_input_image_latents_tensor(input_image=img, tiled=False),
                "d": m.dino_encoder.encode_video(video=None, per_cam=per_cam, concat_mode="robotwin",
                                                 **m._dino_encode_kwargs(), first_frame_only=True),
                "p": m._encode_first_frame_pointmap_raw(tiled=False, per_cam_depth=inp["per_cam_depth"]),
                "context": context, "cmask": cmask}

    def anchors(self, inputs: Sequence[dict], prompts: Sequence[str], samples: int = 1) -> dict:
        """The first-frame latents (video, DINO, pointmap) and text + proprio context of each observation."""
        ps = [self._anchors_one(i, p) for i, p in zip(inputs, prompts)]
        return {k: torch.cat([p[k] for p in ps], 0).repeat_interleave(samples, 0) for k in ps[0]}

    def _joint_velocity(self, x: dict, t: dict, anc: dict, gt_action=None):
        m = self.model
        fuse = bool(getattr(m.video_expert, "fuse_vae_embedding_in_latents", False))
        return m._predict_joint_noise_unified_impl(
            latents_video=x["v"], latents_dino=x["d"], latents_pointmap=x["p"], latents_action=x["a"],
            timestep_video=t["v"], timestep_dino=t["d"], timestep_pointmap=t["p"], timestep_action=t["a"],
            context=anc["context"], context_mask=anc["cmask"], fuse_vae_embedding_in_latents=fuse, gt_action=gt_action)

    def imagine(self, inputs: Sequence[dict] | dict, prompts: Sequence[str] | None = None, samples: int = 1,
                steps: int | None = None, given_action: np.ndarray | None = None, steer: Steer | None = None,
                guide_visual: bool = False, decode: bool = True) -> dict:
        """Joint generation of the future (RGB composite, DINO, pointmap) and the action chunk from each observation.

        ``given_action`` [B, H, 7] env actions: the action stream is held clean at these (timestep 0); the visual
        streams never attend to it (Flex-π's attention is one-way), which this makes measurable. ``steer``: project
        the action stream's estimates onto the command (as ``chunks`` does) and, with ``guide_visual``, also take
        Polyak gradient steps on the *visual* latents that lower the co-generated chunk's displacement error,
        through the action expert reading the imagined future. Returns ``frames`` [B, T, 448, 512, 3] uint8
        (``decode``), ``action`` [B, H, 7] env actions, the clean latents and the time taken."""
        from vlmrl.flexpi.steer import project_env
        m = self.model
        t0 = time.time()
        anc = inputs if isinstance(inputs, dict) else self.anchors(inputs, prompts, samples)
        B = anc["v"].shape[0]
        lt = (int(self.cfg.data.train.num_frames) - 1) // int(self.cfg.data.train.action_video_freq_ratio)
        lt = lt // m.vae.temporal_downsample_factor + 1
        nd = 1 + len(range(1, lt, m.dino_temporal_stride))
        rn = lambda *s: torch.randn(s, generator=self.gen).to(self.device, torch.bfloat16)
        x = {"v": rn(B, anc["v"].shape[1], lt, *anc["v"].shape[3:]),
             "d": rn(B, anc["d"].shape[1], nd, *anc["d"].shape[3:]),
             "p": rn(B, anc["p"].shape[1], lt, *anc["p"].shape[3:]),
             "a": m._zero_padded_action(rn(B, self.horizon, m.action_expert.action_dim))}

        def clamp(x):
            return {**x, **{k: torch.cat([anc[k], x[k][:, :, 1:]], 2) for k in ("v", "d", "p")}}

        x = clamp(x)
        z_given = None
        m.act_cond = given_action is not None and self.action_conditioned
        if given_action is not None:
            z_given = self.codec.from_env(torch.as_tensor(np.asarray(given_action, np.float32), device=self.device),
                                          like=torch.zeros(x["a"].shape, device=self.device)).to(torch.bfloat16)
            x["a"] = z_given
        n = steps or self.steps
        sch = {"v": m.infer_video_scheduler, "d": m.infer_dino_scheduler, "p": m.infer_pointmap_scheduler,
               "a": m.infer_action_scheduler}
        sig = {k: [float(s) / sc.num_train_timesteps
                   for s in sc.build_inference_schedule(n, device="cpu", dtype=torch.float32)[0]] + [0.0]
               for k, sc in sch.items()}
        T = lambda k, i: torch.full((B,), sig[k][i] * sch[k].num_train_timesteps, device=self.device, dtype=torch.bfloat16)
        for i in range(n):
            t = {k: T(k, i) for k in sch}
            if z_given is not None:
                t["a"] = torch.zeros_like(t["a"])
            if guide_visual and steer is not None:
                x = self._guide_visual(x, t, sig["a"][i], anc, steer, clamp)
            with torch.no_grad():
                pv, pd, pp, pa = self._joint_velocity(x, t, anc, gt_action=z_given if m.act_cond else None)
            for k, v in (("v", pv), ("d", pd), ("p", pp)):
                x[k] = (x[k].float() + (sig[k][i + 1] - sig[k][i]) * v.float()).to(torch.bfloat16)
            if z_given is None:
                s, s1 = sig["a"][i], sig["a"][i + 1]
                xa, va = x["a"].float(), pa.float()
                x0, eps = xa - s * va, xa + (1 - s) * va
                if steer is not None:
                    a = project_env(self.codec.to_env(x0), steer.disp, steer.n, steer.gain, steer.grip, seg=steer.seg)
                    x0 = self.codec.from_env(a, like=x0)
                x["a"] = m._zero_padded_action(((1 - s1) * x0 + s1 * eps).to(torch.bfloat16))
            x = clamp(x)
        m.act_cond = False
        out = {"action": self.to_env(x["a"]), "latents": x, "sec": time.time() - t0}
        if decode:
            out["frames"] = self.decode(x["v"])
        return out

    def _guide_visual(self, x, t, s, anc, steer: Steer, clamp):
        """Polyak gradient steps on all latents (visual and action) lowering the displacement error of the
        co-generated chunk's clean estimate, through the joint forward (the action expert reads the future)."""
        from vlmrl.flexpi.steer import segment_error
        keys = ("v", "d", "p", "a")
        for _ in range(steer.guide_iters):
            xs = {k: x[k].detach().float().requires_grad_(True) for k in keys}
            with torch.enable_grad():
                _, _, _, pa = self._joint_velocity({k: v.to(torch.bfloat16) for k, v in xs.items()}, t, anc)
                a = self.codec.to_env(xs["a"] - s * pa.float())
                loss = 0.5 * (segment_error(a, steer.disp, steer.n, steer.gain, steer.seg) ** 2).sum((1, 2))
                grads = torch.autograd.grad(loss.sum(), [xs[k] for k in keys])
            gn = sum((g.flatten(1) ** 2).sum(1) for g in grads).clamp(min=1e-12)
            eta = steer.guide_lr * loss.detach() / gn
            x = clamp({k: (xs[k] - eta.view(-1, *[1] * (xs[k].ndim - 1)) * g).detach().to(torch.bfloat16)
                       for k, g in zip(keys, grads)})
        return x

    @torch.no_grad()
    def decode(self, latents_video: torch.Tensor) -> np.ndarray:
        """Video latents [B, C, T', h, w] -> RGB composites [B, T, 448, 512, 3] uint8."""
        out = []
        for b in range(latents_video.shape[0]):
            v = self.model.vae.decode(latents_video[b:b + 1], device=self.device, tiled=False)
            out.append(((v[0].float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy())
        return np.stack(out)


def clip_depth(obs: dict) -> dict:
    """The observation with its normalized depth buffers in [0, 1] (NaN read as the far plane): the far plane can read
    a hair above 1, and a rare frame has NaNs, which robosuite's metric conversion rejects."""
    return {k: (np.clip(np.nan_to_num(v, nan=1.0), 0.0, 1.0) if k.endswith("_depth") else v) for k, v in obs.items()}


def split_views(composite: np.ndarray) -> dict[str, np.ndarray]:
    """A T-shape composite [..., 448, 512, 3] -> {"wrist": [..., 288, 512, 3], "agentview": [..., 160, 256, 3]}."""
    return {"wrist": composite[..., :288, :, :], "agentview": composite[..., 288:, :256, :]}
