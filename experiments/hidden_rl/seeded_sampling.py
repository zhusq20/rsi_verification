"""SGLang local-only logit processor. One independent CUDA stream of draws per answer."""

import torch
from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor


class ExponentialRace(CustomLogitProcessor):
    def __call__(self, logits, custom_param_list):
        # Sampling via argmax(softmax(logits / temperature) / Exp(1)), as in
        # rollout.Policy. Store RNG state on each request across batch changes.
        probs = torch.softmax(logits.float() / 0.75, dim=-1)
        noise = torch.empty_like(probs)
        for row, params in zip(noise, custom_param_list, strict=True):
            if "rng" not in params:
                params["rng"] = torch.Generator(device=logits.device).manual_seed(
                    params["seed"]
                )
            row.exponential_(generator=params["rng"])
        return probs / noise
