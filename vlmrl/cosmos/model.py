"""Cosmos3-Edge forward dynamics through diffusers' ``Cosmos3OmniPipeline`` (diffusers >= 0.43, torch, a GPU).

``CosmosFD.rollout`` imagines the frames that follow a conditioning canvas under a sequence of 16-action chunks,
autoregressively as the model card does: each chunk is conditioned on the previous chunk's last generated frame and
returns ``chunk + 1`` frames (its first is the conditioning frame, regenerated). The diffusion settings are the
model card's (30 UniPC steps, flow shift 10, no classifier-free guidance); the safety checker is off (it needs the
gated guardrail repository).
"""
from __future__ import annotations

import numpy as np

from vlmrl.cosmos.canvas import Layout

MODEL = "nvidia/Cosmos3-Edge"
DOMAIN = "droid_lerobot"


class CosmosFD:
    def __init__(self, repo: str = MODEL, device: str = "cuda", steps: int = 30, shift: float = 10.0,
                 domain: str = DOMAIN):
        import torch
        from diffusers import Cosmos3OmniPipeline
        from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
        self.torch, self.device, self.steps, self.domain = torch, device, steps, domain
        pipe = Cosmos3OmniPipeline.from_pretrained(repo, torch_dtype=torch.bfloat16, enable_safety_checker=False)
        pipe.to(device)
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=shift,
                                                             use_karras_sigmas=False)
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe

    def chunk(self, image: np.ndarray, actions: np.ndarray, prompt: str, layout: Layout, fps: float,
              seed: int = 0, mode: str = "forward_dynamics") -> tuple[np.ndarray, np.ndarray | None]:
        """One chunk: ((chunk + 1, H, W, 3) uint8 frames, the predicted actions for ``mode="policy"``)."""
        from diffusers import CosmosActionCondition
        from PIL import Image
        torch = self.torch
        acts = torch.as_tensor(np.asarray(actions, np.float32)) if actions is not None else None
        cond = CosmosActionCondition(mode=mode, chunk_size=16 if acts is None else len(acts), domain_name=self.domain,
                                     resolution_tier=layout.resolution_tier, raw_actions=acts,
                                     image=Image.fromarray(np.asarray(image, np.uint8)), view_point=layout.view_point)
        out = self.pipe(prompt=prompt, action=cond, fps=fps, num_inference_steps=self.steps, guidance_scale=1.0,
                        generator=torch.Generator(device=self.device).manual_seed(int(seed)),
                        use_system_prompt=False, output_type="np", enable_safety_check=False)
        video = np.asarray(out.video)
        if video.dtype != np.uint8:
            video = (np.clip(video, 0, 1) * 255).round().astype(np.uint8)
        act = out.action[0].float().numpy() if out.action else None
        return video, act

    def inverse(self, video: np.ndarray, prompt: str, layout: Layout, fps: float, seed: int = 0) -> np.ndarray:
        """Inverse dynamics: (chunk + 1, H, W, 3) frames -> the (chunk, 10) normalized action rows connecting them."""
        from diffusers import CosmosActionCondition
        from PIL import Image
        torch = self.torch
        frames = [Image.fromarray(np.asarray(f, np.uint8)) for f in video]
        cond = CosmosActionCondition(mode="inverse_dynamics", chunk_size=len(frames) - 1, domain_name=self.domain,
                                     resolution_tier=layout.resolution_tier, video=frames, view_point=layout.view_point)
        out = self.pipe(prompt=prompt, action=cond, fps=fps, num_inference_steps=self.steps, guidance_scale=1.0,
                        generator=torch.Generator(device=self.device).manual_seed(int(seed)),
                        use_system_prompt=False, output_type="np", enable_safety_check=False)
        return out.action[0].float().numpy()

    def rollout(self, image: np.ndarray, chunks: list[np.ndarray], prompt: str, layout: Layout, fps: float,
                seed: int = 0) -> np.ndarray:
        """Chain chunks; returns (1 + 16 * len(chunks), H, W, 3) frames (the first: chunk 0's regenerated
        conditioning frame)."""
        frames, cond = [], image
        for k, a in enumerate(chunks):
            v, _ = self.chunk(cond, a, prompt, layout, fps, seed=seed + k)
            frames.extend(v if k == 0 else v[1:])
            cond = v[-1]
        return np.stack(frames)
