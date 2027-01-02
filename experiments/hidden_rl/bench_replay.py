"""Shadow one initial training batch. No optimizer, no training writes."""

import json
import sys
import time

import torch
from bench_decode import Tail, events
from hidden_data import OUT, order, read
from rollout import Policy


class AdaptiveGraph:
    """Re-use all sampling slots, replace only attention after most answers have stopped."""

    def __init__(self, p, tail, validate=False):
        self.p = p
        self.base = p.graph
        self.tail = tail
        self.ended = torch.zeros(p.b, dtype=torch.bool, device="cuda")
        self.i = 0
        self.active = None
        self.probes = []
        self.validate = validate

    def replay(self):
        p = self.p
        self.i += 1
        word = p.ids[:, 0]
        self.ended.logical_or_(
            (word == p.tok.eos_token_id) | (word == p.tok.pad_token_id)
        )
        if self.i % 16 == 0:
            alive = [i for i, done in enumerate(self.ended.tolist()) if not done]
            if 0 < len(alive) <= self.tail.width and alive != self.active:
                self.active = alive
                self.tail.choose(alive)
        if self.active is None:
            self.base.replay()
            return
        if self.validate and self.i % 64 == 0:
            # Full and compact graphs write identical live K/V to the same positions.
            # Compare pre-sampling logits for every live answer.
            self.base.replay()
            ix = self.tail.rows[: len(self.active)]
            gold = p.logits[ix].clone()
            self.tail.graph.replay()
            assert torch.equal(gold, p.logits[ix]), self.i
            spans = []
            for g in (self.base, self.tail.graph, self.tail.graph, self.base):
                a, b = events()
                a.record()
                g.replay()
                b.record()
                spans.append((a, b))
            torch.cuda.synchronize()
            ms = [a.elapsed_time(b) for a, b in spans]
            self.probes.append(
                dict(
                    pos=self.i,
                    live=len(self.active),
                    full=(ms[0] + ms[3]) / 2,
                    compact=(ms[1] + ms[2]) / 2,
                )
            )
        self.tail.graph.replay()


@torch.no_grad()
def main(rank):
    torch.manual_seed(42)
    p = Policy(32, 4096, full_prefill=True)
    tail = Tail(p)
    data = order()[rank * 8 : rank * 8 + 8]
    saved = read(OUT / "single" / f"paid-1-{rank}.jsonl")
    p.graph = AdaptiveGraph(p, tail, validate=True)
    t = time.time()
    res = p.generate(data, 4, saved[0]["seed"], check=True)
    print("wall_including_probes", time.time() - t)
    probes = p.graph.probes
    print("probes", json.dumps(probes))
    exact = sum(
        (r["tokens"], r["stopped"]) == (s["tokens"], s["stopped"])
        for r, s in zip(res, saved, strict=True)
    )
    print(
        "exact",
        exact,
        "of",
        len(saved),
        "compact/full",
        sum(z["compact"] for z in probes) / sum(z["full"] for z in probes),
    )
    assert exact == len(saved)


if __name__ == "__main__":
    main(int(sys.argv[1]))
