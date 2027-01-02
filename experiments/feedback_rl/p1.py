"""Projection pilot. Pair vectors, SVD and sensitivity limits precede all scoring."""

import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from design import (
    ROOT,
    VISITS,
    BUDGET,
    SIGMA,
    LR,
    SEEDS,
    BATCHES,
    RANKS,
    MODES,
    dump,
    sequence,
)
from rollout import prompt
from sample import sample
from slime_hidden import SlimePolicy
from train import save


def grid():
    for mode in MODES:
        for k in RANKS:
            for n in BATCHES:
                for seed in SEEDS:
                    yield seed, n, k, mode


def path_for(seed, n, k, mode):
    return ROOT / str(seed) / "p1" / f"n{n}-k{k}-{mode}"


def basis_and_cap(u, k, cap):
    # u holds two unit vectors per question. Use the much smaller Gram matrix.
    gram = (u @ u.T).double()
    vals, vectors = torch.linalg.eigh(gram)
    assert vals[-k] > 1e-9
    basis = (vectors[:, -k:] / vals[-k:].sqrt()).T.float() @ u
    h = (u @ basis.T).reshape(-1, 2, k).double()
    # Each pair difference changes by at most 2. The mean of the two norms
    # upper bounds the norm of every possible signed mean.
    sensitivity = h.norm(dim=2).mean(1)
    factor = (cap / sensitivity.clamp_min(1e-30)).clamp(max=1.0)
    h = h * factor[:, None, None]
    return basis, h


class Adapter:
    def __init__(self, policy):
        self.policy = policy
        policy.model.requires_grad_(False)
        self.w = policy.model.model.layers[-1].mlp.down_proj.weight
        self.base = self.w.detach().float()
        self.w.requires_grad_(True)

    def reset(self, seed):
        torch.manual_seed(seed)
        self.a = torch.nn.Parameter(torch.empty(8, self.w.shape[1], device="cuda"))
        torch.nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.b = torch.nn.Parameter(torch.zeros(self.w.shape[0], 8, device="cuda"))
        self.opt = torch.optim.AdamW([self.a, self.b], lr=LR, weight_decay=0.0)
        self.merge()

    @torch.no_grad()
    def merge(self):
        self.w.copy_(self.base + self.b @ self.a)
        self.policy.sync()

    def grad(self, ids, row):
        tail = row["tokens"]
        x = torch.tensor([ids + tail], device="cuda")
        logits = self.policy.model(
            input_ids=x[:, :-1], use_cache=False, logits_to_keep=len(tail)
        ).logits[0]
        logp = -F.cross_entropy(
            logits.float() / 0.75, x[0, -len(tail) :], reduction="sum"
        )
        (grad,) = torch.autograd.grad(logp, self.w)
        with torch.no_grad():
            g = grad.float()
            return torch.cat([(self.b.T @ g).flatten(), (g @ self.a.T).flatten()])

    def update(self, direction):
        assert torch.isfinite(direction).all()
        for part, p in zip(
            direction.split([self.a.numel(), self.b.numel()]), [self.a, self.b]
        ):
            p.grad = -part.reshape_as(p)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.merge()


def train(adapter, seed, n, k, mode, folder):
    policy = adapter.policy
    data = sequence(seed)
    adapter.reset(seed)
    worker = None
    if mode != "null":
        worker = subprocess.Popen(
            [
                os.environ["JUDGE_PY"],
                str(Path(__file__).with_name("judge_channel.py")),
                str(seed),
                "projection",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        assert worker.stdout.readline().strip() == "READY"
    spent = {q["id"]: 0.0 for q in data[:512]}
    steps = VISITS * 512 // n
    rng = random.Random(710000 + seed)
    noise = random.SystemRandom()
    sigma = 0.0 if mode == "clean" else SIGMA
    cap = SIGMA * math.sqrt(BUDGET / VISITS)
    print("READY", folder, steps)
    for step in range(1, steps + 1):
        t = time.time()
        pos = (step - 1) * n
        qs = data[pos : pos + n]
        rows = sample(policy, qs, 4, seed * 1000000 + 128 + pos * 4)
        sampled = time.time()
        ordered = []
        vectors = []
        for i, q in enumerate(qs):
            ids = prompt(policy.tok, q)
            four = rows[4 * i : 4 * i + 4]
            assert all(r["id"] == q["id"] for r in four)
            rng.shuffle(four)
            ordered.extend(
                {key: r[key] for key in ("id", "stopped", "response")} for r in four
            )
            for j in (0, 2):
                v = adapter.grad(ids, four[j]) - adapter.grad(ids, four[j + 1])
                vectors.append(F.normalize(v, dim=0))
        basis, h = basis_and_cap(torch.stack(vectors), k, cap)
        if mode == "limited":
            cost = (h.norm(dim=2).mean(1) / sigma).square().tolist()
            for q, c in zip(qs, cost, strict=True):
                spent[q["id"]] += c
            assert max(spent.values()) <= BUDGET + 1e-10
        if worker:
            worker.stdin.write(
                json.dumps(dict(rows=ordered, h=h.tolist(), sigma=sigma)) + "\n"
            )
            worker.stdin.flush()
            release = json.loads(worker.stdout.readline())
        else:
            release = [noise.gauss(0, sigma) / n for _ in range(k)]
        z = torch.tensor(release, dtype=torch.float32, device="cuda")
        direction = z @ basis
        adapter.update(direction)
        info = dict(
            seed=seed,
            batch=n,
            rank=k,
            mode=mode,
            step=step,
            steps=steps,
            answers=len(rows),
            max_spent=max(spent.values()) if mode == "limited" else None,
            update_norm=direction.norm().item(),
            release=release,
            noise_rms=sigma * math.sqrt(k) / n,
            weight_delta=(adapter.w.detach().float() - adapter.base).norm().item(),
            sampling_s=sampled - t,
            seconds=time.time() - t,
            end=time.time(),
        )
        if step % max(1, 512 // n) == 0:
            save(
                folder / "adapter.pt",
                lambda p: torch.save(
                    dict(
                        a=adapter.a.detach(),
                        b=adapter.b.detach(),
                        opt=adapter.opt.state_dict(),
                        step=step,
                        spent=spent,
                    ),
                    p,
                ),
            )
        dump(folder / f"step-{step}.json", info)
        dump(folder / "progress.json", info)
        print(info)
    if worker:
        worker.stdin.close()
        assert worker.wait(timeout=60) == 0
    dump(folder / "complete.json", info)


def main(gpu):
    torch.cuda.set_device(0)
    policy = SlimePolicy(0, 16)
    adapter = Adapter(policy)
    for args in grid():
        if (ROOT / "P1_PAUSED.json").exists():
            break
        folder = path_for(*args)
        try:
            folder.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        dump(folder / "worker.json", dict(gpu=gpu, pid=os.getpid(), start=time.time()))
        train(adapter, *args, folder)
    print("TRAINING QUEUE DRAINED", gpu)


if __name__ == "__main__":
    main(int(sys.argv[1]))
