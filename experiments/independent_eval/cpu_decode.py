"""BF16 CPU fallback with shared prompt prefill and one RNG per answer."""

import os
from pathlib import Path
import time

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
from rollout import prompt
from online import validate
from panel import DEST
from target import PLAN, SEED0, DRAWS, read, sha

STOP = {151643, 151645}
PATH = Path(os.environ["WORK"]) / DEST.name


class Linear(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        assert layer.bias is None
        self.packed = torch.ops.mkldnn._reorder_linear_weight(layer.weight.detach(), 64)

    def forward(self, x):
        shape = x.shape
        y = torch.ops.mkldnn._linear_pointwise(
            x.reshape(-1, shape[-1]), self.packed, None, "none", [], None
        )
        return y.view(*shape[:-1], -1)


class Engine:
    def __init__(self, arm):
        path = PATH / (arm + ".pt")
        assert sha(path) == read(PLAN)["models"][arm]
        self.tok = AutoTokenizer.from_pretrained(os.environ["MODEL"])
        config = AutoConfig.from_pretrained(os.environ["MODEL"])
        with torch.device("meta"):
            self.model = AutoModelForCausalLM.from_config(
                config, dtype=torch.bfloat16, attn_implementation="sdpa"
            )
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        self.model.load_state_dict(state, strict=True, assign=True)
        self.model.eval()
        base = self.model.model
        base.rotary_emb = type(base.rotary_emb)(config, device="cpu")
        assert all(p.dtype == torch.bfloat16 for p in self.model.parameters())
        assert torch.equal(self.model.lm_head.weight, base.embed_tokens.weight)
        self.rope = base.rotary_emb(base.embed_tokens.weight, torch.arange(4096)[None])
        probe = torch.tensor(
            [
                prompt(
                    self.tok, dict(prompt="Print the sum of two integers.", examples=[])
                )
            ]
        )
        prefix = self.model.model(probe[:, :-1], use_cache=True).past_key_values
        ref = (
            self.model(probe[:, -1:], past_key_values=prefix, use_cache=True)
            .logits[:, -1, :]
            .float()
        )
        for name, layer in list(self.model.named_modules()):
            if isinstance(layer, torch.nn.Linear):
                parent, _, attr = name.rpartition(".")
                setattr(self.model.get_submodule(parent), attr, Linear(layer))
        self.storage(1, probe.size(1))
        self.prefill(probe[:, :-1], 0, 1, 0)
        test = self.decode(probe[:, -1:], probe.size(1) - 1, torch.tensor([0])).float()
        sim = torch.nn.functional.cosine_similarity(ref, test).item()
        print(
            "CPU vs HF", arm, sim, ref.argmax().item(), test.argmax().item(), flush=True
        )
        assert sim > 0.999 and ref.argmax() == test.argmax()

    def storage(self, batch, length):
        self.kv = torch.empty(28, 2, batch, 8, length, 128, dtype=torch.bfloat16)

    def prefill(self, ids, start, count, pad):
        n = ids.size(1)
        cache = self.model.model(ids, use_cache=True).past_key_values
        for i in range(28):
            for t, v in enumerate(cache[i]):
                self.kv[i, t, start : start + count, :, pad : pad + n].copy_(v)

    def decode(self, ids, pos, padding):
        b = ids.size(0)
        m = self.model.model
        x = m.embed_tokens(ids)
        cos, sin = (v[0, pos - padding].unsqueeze(1) for v in self.rope)
        mask = torch.zeros((b, 1, 1, pos + 1), dtype=x.dtype)
        mask.masked_fill_(
            torch.arange(pos + 1)[None, None, None, :] < padding[:, None, None, None],
            float("-inf"),
        )
        for i, layer in enumerate(m.layers):
            a = layer.self_attn
            h = layer.input_layernorm(x)
            q = a.q_norm(a.q_proj(h).view(b, 16, 1, 128))
            k = a.k_norm(a.k_proj(h).view(b, 8, 1, 128))
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            keys, values = self.kv[i, :, :b, :, : pos + 1]
            keys[:, :, pos:] = k
            values[:, :, pos:] = a.v_proj(h).view(b, 8, 1, 128)
            y = sdpa(q.reshape(b, 8, 2, 128), keys, values, attn_mask=mask)
            x = x + a.o_proj(y.reshape(b, 1, 2048))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.model.lm_head(m.norm(x)[:, 0])

    def generate(self, qs, start):
        t = time.monotonic()
        prompts = [prompt(self.tok, q) for q in qs]
        width = max(map(len, prompts))
        b = len(qs) * DRAWS
        self.storage(b, width + 2048)
        pads = []
        for i, seq in enumerate(prompts):
            pad = width - len(seq)
            pads.extend([pad] * DRAWS)
            if pad:
                self.kv[:, :, i * DRAWS : (i + 1) * DRAWS, :, :pad].zero_()
            self.prefill(torch.tensor([seq]), i * DRAWS, DRAWS, pad)
        pads = torch.tensor(pads)
        base = SEED0 + start * DRAWS
        uniforms = torch.stack(
            [
                torch.rand(
                    2048,
                    generator=torch.Generator().manual_seed(base + i),
                    dtype=torch.float64,
                )
                for i in range(b)
            ]
        )
        tokens = [[] for _ in range(b)]
        live = list(range(b))
        ids = torch.tensor([[seq[-1]] for seq in prompts for _ in range(DRAWS)])
        for j in range(2048):
            logits = self.decode(ids, width - 1 + j, pads)
            probs = torch.softmax(logits.float() / 0.75, dim=-1)
            # Inverse CDF uses one independent uniform per request and position.
            cdf = probs.cumsum(dim=-1, dtype=torch.float64)
            u = uniforms[live, j, None] * cdf[:, -1:]
            ids = torch.searchsorted(cdf, u.contiguous(), right=True)
            for idx, (i, v) in enumerate(
                zip(live, ids.flatten().tolist(), strict=True)
            ):
                tokens[i].append(v)
            if j in (9, 99, 511, 1023, 1535, 2047):
                print(
                    "CPU",
                    start,
                    j + 1,
                    len(live),
                    round(time.monotonic() - t, 1),
                    flush=True,
                )
            # Move a surviving row into each hole. Preserve request RNG, position and KV history.
            for k in reversed(range(len(live))):
                if tokens[live[k]][-1] not in STOP:
                    continue
                last = len(live) - 1
                if k != last:
                    self.kv[:, :, k, :, : width + j].copy_(
                        self.kv[:, :, last, :, : width + j]
                    )
                    live[k] = live[last]
                    ids[k] = ids[last]
                    pads[k] = pads[last]
                live.pop()
            if not live:
                break
            ids = ids[: len(live)]
            pads = pads[: len(live)]
        rows = [
            dict(
                id=qs[i // DRAWS]["id"],
                slot=i % DRAWS,
                seed=base + i,
                tokens=tail,
                stopped=tail[-1] in STOP,
                response=self.tok.decode(tail, skip_special_tokens=True),
            )
            for i, tail in enumerate(tokens)
        ]
        validate(rows, qs, DRAWS, base)
        del self.kv
        return rows
