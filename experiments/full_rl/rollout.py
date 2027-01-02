"""GPU-local rollout, with in-place weights shared with the full policy."""

import json
import os
import time
from pathlib import Path

import torch
from flash_attn import flash_attn_with_kvcache
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

OUT = Path(os.environ["OUT"])


def read(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def write(path, rows):
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    tmp.replace(path)


def prompt(tok, q):
    instruction = (
        "Write a complete Python 3 program using standard input and output. Return only the code in one python code block.\n\n"
        if "examples" in q
        else "Use at most three short lines of calculation. No headings. Put the final answer in \\boxed{}.\n\n"
    )
    return tok.apply_chat_template(
        [dict(role="user", content=instruction + q["prompt"])],
        add_generation_prompt=True,
        enable_thinking=False,
    )


class Policy:
    def __init__(self, batch=64, capacity=6144, *, full_prefill=False):
        self.full_prefill = full_prefill
        self.tok = AutoTokenizer.from_pretrained(os.environ["MODEL"])
        self.model = AutoModelForCausalLM.from_pretrained(
            os.environ["MODEL"],
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map={"": torch.cuda.current_device()},
        ).eval()
        m = self.model
        self.n = sum(p.numel() for p in m.parameters())
        assert self.n > 1_600_000_000 and all(p.requires_grad for p in m.parameters())
        assert m.lm_head.weight is m.model.embed_tokens.weight
        print("POLICY", self.n, flush=True)
        self.b = batch
        self.cap = capacity
        self.ids = torch.zeros(batch, 1, dtype=torch.long, device="cuda")
        self.len = torch.zeros(batch, dtype=torch.int32, device="cuda")
        self.cache = torch.empty(
            (28, 2, batch, capacity, 8, 128), device="cuda", dtype=torch.bfloat16
        )
        with torch.no_grad():
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    self.decode()
            torch.cuda.current_stream().wait_stream(s)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.logits = self.decode()

    def decode(self):
        m = self.model.model
        x = m.embed_tokens(self.ids)
        cos, sin = m.rotary_emb(x, self.len.long()[:, None])
        for i, layer in enumerate(m.layers):
            att = layer.self_attn
            h = layer.input_layernorm(x)
            q = att.q_norm(att.q_proj(h).view(self.b, 1, 16, 128))
            k = att.k_norm(att.k_proj(h).view(self.b, 1, 8, 128))
            v = att.v_proj(h).view(self.b, 1, 8, 128)
            q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=2)
            h = flash_attn_with_kvcache(
                q, self.cache[i, 0], self.cache[i, 1], k, v, cache_seqlens=self.len
            )
            x = x + att.o_proj(h.view(self.b, 1, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.model.lm_head(m.norm(x)[:, 0]).float()

    @torch.no_grad()
    def generate(self, qs, k, seed, limit=2048, greedy=False, check=False):
        t = time.time()
        inputs = [prompt(self.tok, q) for q in qs for _ in range(k)]
        n = len(inputs)
        assert 0 < n <= self.b and max(map(len, inputs)) + limit <= self.cap
        self.len.zero_()
        self.ids.zero_()
        first_logits = []
        chunk_size = k if self.full_prefill else 16
        for a in range(0, n, chunk_size):
            part = inputs[a : a + chunk_size]
            if self.full_prefill:
                # One unpadded reference forward per question. Broadcast its
                # prefix KV to the k independent answer slots.
                assert all(x == part[0] for x in part)
                width = len(part[0])
                lengths = [width] * k
                pre = torch.tensor([part[0]], device="cuda")
                output = self.model(input_ids=pre, logits_to_keep=1, use_cache=True)
                first_logits.append(output.logits[:, -1].float().expand(k, -1))
                state = output.past_key_values
                del output
            else:
                lengths = [len(x) - 1 for x in part]
                width = max(lengths)
                pre = torch.tensor(
                    [x[:-1] + [0] * (width - len(x) + 1) for x in part], device="cuda"
                )
                state = self.model.model(input_ids=pre, use_cache=True).past_key_values
            for i, (key, value) in enumerate(state):
                for j, src in enumerate([key, value]):
                    self.cache[i, j, a : a + len(part), :width].copy_(
                        src.transpose(1, 2)
                    )
            del state
            self.len[a : a + len(part)] = torch.tensor(lengths, device="cuda")
            self.ids[a : a + len(part), 0] = torch.tensor(
                [x[-1] for x in part], device="cuda"
            )
        rng = torch.Generator(device="cuda").manual_seed(seed)
        tokens = torch.empty((limit, n), device="cuda", dtype=torch.long)
        ended = torch.zeros(n, dtype=torch.bool, device="cuda")
        eos, pad = self.tok.eos_token_id, self.tok.pad_token_id
        for i in range(limit):
            if i == 0 and self.full_prefill:
                scores = torch.cat(first_logits)
            else:
                self.graph.replay()
                scores = self.logits[:n]
            if check and i in (0, 8):
                sample = torch.tensor(
                    [inputs[0] + tokens[:i, 0].tolist()], device="cuda"
                )
                ref = (
                    self.model(input_ids=sample, logits_to_keep=1, use_cache=False)
                    .logits[0, -1]
                    .float()
                )
                cos = torch.nn.functional.cosine_similarity(
                    ref, scores[0], dim=0
                ).item()
                print(
                    "decode check",
                    i,
                    cos,
                    ref.argmax().item(),
                    scores[0].argmax().item(),
                )
                assert cos > 0.998
            if greedy:
                word = scores.argmax(-1)
            else:
                word = (
                    torch.softmax(scores / 0.75, dim=-1)
                    / torch.empty_like(scores).exponential_(generator=rng)
                ).argmax(-1)
            tokens[i] = word
            self.ids[:n, 0] = word
            if i or not self.full_prefill:
                self.len.add_(1)
            ended.logical_or_((word == eos) | (word == pad))
            if i % 16 == 15 and ended.all().item():
                break
        rows = []
        for j, tail in enumerate(tokens[: i + 1].T.tolist()):
            stop = next((z + 1 for z, w in enumerate(tail) if w in (eos, pad)), None)
            tail = tail[:stop]
            rows.append(
                dict(
                    id=qs[j // k]["id"],
                    slot=j % k,
                    seed=seed,
                    tokens=tail,
                    stopped=stop is not None,
                    response=self.tok.decode(tail, skip_special_tokens=True),
                )
            )
        print(
            "rollout",
            n,
            i + 1,
            sum(len(x["tokens"]) for x in rows),
            round(time.time() - t, 2),
        )
        return rows


if __name__ == "__main__":
    rank = int(os.environ["RANK"])
    p = Policy(64, 4096)
    for task in ("math", "code"):
        qs = read(OUT / f"{task}_pilot.jsonl")[rank::8]
        for j in (0, 8):
            path = OUT / f"{task}_pilot_{rank}_{j}.jsonl"
            if not path.exists():
                write(
                    path,
                    p.generate(
                        qs[j : j + 8],
                        8,
                        10000 * (1 + (task == "code")) + rank * 100 + j,
                        check=j == 0,
                    ),
                )
