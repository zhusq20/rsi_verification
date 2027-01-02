"""Standalone shadow benchmark. Never loaded by the running trainers."""

import json
import statistics

import torch
from flash_attn import flash_attn_with_kvcache
from hidden_data import OUT, order, read
from rollout import Policy, prompt
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


class Tail:
    """Capture a small decode graph, leaving the original cache and random draws indexed by slot."""

    def __init__(self, p, width=8):
        self.p = p
        self.width = width
        self.rows = torch.arange(width, device="cuda", dtype=torch.long)
        self.live = torch.ones(width, device="cuda", dtype=torch.bool)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.decode()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.decode()

    def choose(self, slots):
        assert 0 < len(slots) <= self.width
        # Empty positions use distinct terminated rows. No cache write collisions.
        ids = list(slots) + [z for z in range(self.p.b) if z not in slots]
        self.rows.copy_(torch.tensor(ids[: self.width], device="cuda"))
        self.live.copy_(torch.arange(self.width, device="cuda") < len(slots))

    def decode(self):
        p = self.p
        b = p.b
        m = p.model.model
        idx = self.rows.int()
        lens = p.len[self.rows].masked_fill(~self.live, 0)
        x = m.embed_tokens(p.ids)
        cos, sin = m.rotary_emb(x, p.len.long()[:, None])
        for i, layer in enumerate(m.layers):
            att = layer.self_attn
            h = layer.input_layernorm(x)
            q = att.q_norm(att.q_proj(h).view(b, 1, 16, 128))
            k = att.k_norm(att.k_proj(h).view(b, 1, 8, 128))
            v = att.v_proj(h).view(b, 1, 8, 128)
            q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=2)
            h = flash_attn_with_kvcache(
                q[self.rows],
                p.cache[i, 0],
                p.cache[i, 1],
                k[self.rows],
                v[self.rows],
                cache_seqlens=lens,
                cache_batch_idx=idx,
                num_splits=1,
            )
            h = torch.zeros_like(q).index_copy_(0, self.rows, h)
            x = x + att.o_proj(h.view(b, 1, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        z = p.model.lm_head(m.norm(x)[:, 0]).float()
        p.logits.copy_(z)


def events():
    return [torch.cuda.Event(enable_timing=True) for _ in range(2)]


@torch.no_grad()
def main():
    torch.manual_seed(42)
    p = Policy(32, 4096, full_prefill=True)
    p.cache.normal_(0, 0.5)
    tail = Tail(p)
    data = order()
    # Same question lengths, slot lifetimes, and teacher-forced next inputs as the archived batch.
    # Time paired single-token forwards on shared simulated KV entries, not training wall time.
    pairs = []
    for rank in (0, 1, 2, 3):
        saved = read(OUT / "single" / f"paid-1-{rank}.jsonl")
        lengths = [len(r["tokens"]) for r in saved]
        base = [
            len(prompt(p.tok, q))
            for q in data[rank * 8 : rank * 8 + 8]
            for _ in range(4)
        ]
        for i in range(64, max(lengths), 128):
            slots = [j for j, x in enumerate(lengths) if x > i]
            if len(slots) > 8:
                continue
            p.len.copy_(torch.tensor([x + i - 1 for x in base], device="cuda"))
            p.ids[:, 0].copy_(
                torch.tensor(
                    [r["tokens"][min(i, len(r["tokens"])) - 1] for r in saved],
                    device="cuda",
                )
            )
            tail.choose(slots)
            ix = tail.rows[: len(slots)]
            p.graph.replay()
            gold = p.logits[ix].clone()
            tail.graph.replay()
            z = p.logits[ix]
            exact = torch.equal(gold, z)
            full = p.len.clone()
            reduced = torch.zeros_like(p.len)
            reduced[ix] = full[ix]
            p.len.copy_(reduced)
            p.graph.replay()
            assert torch.equal(gold, p.logits[ix])
            p.len.copy_(full)
            timings = []
            for a in [0, 1, 2, 2, 1, 0]:
                start, end = events()
                p.len.copy_(reduced if a == 2 else full)
                g = (p.graph, tail.graph, p.graph)[a]
                start.record()
                for _ in range(2):
                    g.replay()
                end.record()
                timings.append((start, end))
            torch.cuda.synchronize()
            ms = [start.elapsed_time(end) / 2 for start, end in timings]
            r = dict(
                rank=rank,
                pos=i,
                active=len(slots),
                full=(ms[0] + ms[5]) / 2,
                compact=(ms[1] + ms[4]) / 2,
                masked=(ms[2] + ms[3]) / 2,
                exact=exact,
            )
            print(json.dumps(r))
            pairs.append(r)
    print(
        "pairs",
        len(pairs),
        "median ms",
        *[statistics.median(x[k] for x in pairs) for k in ["full", "compact"]],
        "ratio summed",
        sum(x["compact"] for x in pairs) / sum(x["full"] for x in pairs),
    )


if __name__ == "__main__":
    main()
