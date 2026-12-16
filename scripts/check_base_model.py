"""Can a new base VLM run our recipe? Checks, for one model (e.g. ``allenai/Molmo3-4B``) on one GPU:

1. the HF trainer policy loads with the preset's LoRA targets (and how many modules they match, with examples);
2. a LIBERO protocol sample (system prompt, text history, the current frame, a reply) and a perception question
   tokenize with the loss on the reply only, and one update moves the adapter;
3. with ``--vllm_url`` (a server started with ``scripts/launch_vllm.sh <model> <port> <gpu>``): the saved adapter
   loads into vLLM, greedy replies come back for the same prompts, and the trainer's and vLLM's mean log-prob of
   vLLM's sampled reply agree (``logp_gap``; a large gap means the two do not compute the same model).

    python scripts/check_base_model.py --model allenai/Molmo3-4B \\
        --lora_targets '.*language_model.*\\.(gate_proj|up_proj|down_proj)' --vllm_url http://localhost:8011 --out c.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def protocol_samples():
    """A protocol turn with history and a perception question, built like the corpus builds them."""
    from vlmrl.envs.libero import LiberoTextInterface
    from vlmrl.policy import Sample
    from vlmrl.rollout import context_view
    from vlmrl.types import Obs
    from PIL import Image
    rng = np.random.default_rng(0)
    itf = LiberoTextInterface(object_text=True, reason="motion")
    start = {"instruction": "put the black bowl on the plate"}
    msgs = [{"role": "system", "content": [{"type": "text", "text": itf.system_prompt(start)}]}]
    replies = ["The gripper is open and empty; the black bowl is about 20 cm away: below and to the right. The black "
               "bowl has to be picked up first, so the open gripper should get above it. Move the hand right and "
               'down, with the gripper open.\n{"dx": 8.0, "dy": 0.0, "dz": -6.0, "grip": "open"}',
               'Closing the fingers now will hold the black bowl.\n{"dx": 0.0, "dy": 0.0, "dz": -2.0, "grip": "close"}']
    for j, r in enumerate(replies):
        obs = Obs(image=rng.integers(0, 255, (256, 256, 3), dtype=np.uint8), state=np.array([0, 0, 20, 1.0]),
                  extras={"moved": [8.0, 0, -6.0], "objects": [{"name": "black bowl", "offset": [8.0, 0, -12.0]},
                                                               {"name": "plate", "offset": [-10.0, 5.0, -12.0]}]})
        msgs.append({"role": "user", "content": itf.observation_message(obs, j, None, False)})
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": r}]})
    proto = context_view(msgs[:-1], 1) + [msgs[-1]]
    img = Image.fromarray(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8))
    qa = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text":
           'Point to the plate in the image. Answer as JSON: [{"point_2d": [x, y], "label": ...}], x and y from 0 to '
           "1000."}]}, {"role": "assistant", "content": [{"type": "text", "text":
                                                          '[{"point_2d": [512, 640], "label": "plate"}]'}]}]
    return [Sample(proto, [len(proto) - 1], 1.0, {"traj": 0, "group": 0}),
            Sample(qa, [1], 1.0, {"traj": 1, "group": 1})]


def main():
    import torch
    from vlmrl.policy import HFPolicy
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--lora_targets", default=r".*language_model.*\.(gate_proj|up_proj|down_proj)")
    p.add_argument("--lora_rank", type=int, default=64)
    p.add_argument("--lora_alpha", type=int, default=128)
    p.add_argument("--vllm_url", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--adapter_dir", default="/tmp/check_base_adapter")
    p.add_argument("--system_in_user", action="store_true", help="chat templates without a system role")
    p.add_argument("--chat_template_kwargs", default='{"enable_thinking": false}', help="JSON")
    a = p.parse_args()
    res = {"model": a.model}
    ctk = json.loads(a.chat_template_kwargs)
    pol = HFPolicy(a.model, lora_rank=a.lora_rank, lora_alpha=a.lora_alpha, lora_targets=a.lora_targets,
                   chat_template_kwargs=ctk, system_in_user=a.system_in_user)
    names = [n for n, _ in pol.model.named_modules() if re.fullmatch(a.lora_targets, n.replace("base_model.model.", ""))
             or n.endswith(("gate_proj", "up_proj", "down_proj"))]
    lora = [n for n, _ in pol.model.named_parameters() if "lora_A" in n]
    res.update({"lora_modules": len(lora), "lora_examples": lora[:3], "mlp_modules_seen": names[:3],
                "trainable_params": sum(x.numel() for x in pol.model.parameters() if x.requires_grad)})
    print(json.dumps(res, indent=1), flush=True)
    assert lora, "the LoRA targets match no module"
    samples = protocol_samples()
    b = pol.build_batch(samples)
    for i, s in enumerate(samples):
        reply = s.messages[-1]["content"][0]["text"]
        res[f"reply_tokens_{i}"] = len(pol.tokenizer(reply, add_special_tokens=False)["input_ids"])
        res[f"loss_tokens_{i}"] = float(b["loss_mask"][i].sum())
        res[f"sequence_tokens_{i}"] = int(b["attention_mask"][i].sum())        # image tokens dominate short ones
    logp, mask = pol.token_logprobs(b)
    loss = -(logp * mask).sum() / mask.sum()
    before = next(x for x in pol.model.parameters() if x.requires_grad).detach().clone()
    opt = torch.optim.AdamW([x for x in pol.model.parameters() if x.requires_grad], lr=1e-4)
    opt.zero_grad()
    loss.backward()
    opt.step()
    moved = not torch.equal(before, next(x for x in pol.model.parameters() if x.requires_grad).detach())
    res.update({"loss": float(loss), "adapter_moved": moved})
    pol.save(a.adapter_dir)
    outs = pol.generate([s.messages[:-1] for s in samples], 64, 0.0, 1.0, 2)      # the HF rollout path
    res["hf_replies"] = [o[:300] for o in outs]
    print(json.dumps(res, indent=1), flush=True)
    if a.vllm_url:
        from vlmrl.vllm_client import VLLMServerGenerator
        gen = VLLMServerGenerator(a.vllm_url, a.model, a.adapter_dir + "_sync", chat_template_kwargs=ctk,
                                  system_in_user=a.system_in_user)
        gen.sync(pol, 1)
        prompts = [s.messages[:-1] for s in samples]
        outs = gen.generate(prompts, 128, 0.0, 1.0)
        res["vllm_replies"] = [o[:300] for o in outs]
        ids, lps = getattr(gen, "last_gen_ids", None), getattr(gen, "last_logprobs", None)
        if ids and lps:
            from vlmrl.policy import Sample
            gap = []
            for s, o, gi, lp in zip(samples, outs, ids, lps):
                if not gi:
                    continue
                m = s.messages[:-1] + [{"role": "assistant", "content": [{"type": "text", "text": o}]}]
                bb = pol.build_batch([Sample(m, [len(m) - 1], 1.0, {"traj": 0, "group": 0}, gen_ids=list(gi))])
                with torch.no_grad():
                    tl, tm = pol.token_logprobs(bb)
                gap.append(float((tl * tm).sum() / tm.sum()) - float(lp[0]) / max(1, int(lp[1])))
            res["logp_gap"] = gap
    print(json.dumps(res, indent=1), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
