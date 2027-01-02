"""Task-balanced local interventions using the whole parameter vector."""

import datetime
import os
import sys
import time
import json
import math
import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoTokenizer
from data import OUT, ckpt, prompt, save
from samples import build, raw_mode, classes
from rollout import prompt as tokenize

STEP = 0.0001


def policy(m):
    model = AutoModelForCausalLM.from_pretrained(
        os.environ["MODEL"],
        torch_dtype=torch.float32,
        attn_implementation="sdpa",
        device_map={"": "cuda"},
    ).eval()
    if m != "hidden0":
        state = torch.load(ckpt(), map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(state, strict=True)
    assert model.lm_head.weight is model.model.embed_tokens.weight
    return model, AutoTokenizer.from_pretrained(os.environ["MODEL"])


def score(model, pre, tail):
    x = torch.tensor([pre + tail], device="cuda")
    logits = model(
        input_ids=x[:, :-1], use_cache=False, logits_to_keep=len(tail)
    ).logits
    return -torch.nn.functional.cross_entropy(logits[0] / 0.75, x[0, -len(tail) :])


def dot(x, y):
    # Limit reduction length on CUDA, accumulating chunk dot products.
    return torch.stack(
        [torch.dot(a, b) for a, b in zip(x.split(2**25), y.split(2**25))]
    ).sum()


def norm(x):
    return dot(x, x).sqrt()


def flat_grad(model):
    return torch.cat([p.grad.reshape(-1) for p in model.parameters()])


def pair(model, pre, win, lose, back):
    model.zero_grad(set_to_none=True)
    values = []
    for tokens, sign in [(win, 1), (lose, -1)]:
        with torch.set_grad_enabled(back):
            v = score(model, pre, tokens)
            if back:
                (sign * v).backward()
            values.append(v.detach().item())
        del v
    return values[0] - values[1]


def setup(m, rank, pilot):
    by, data, pairs = build(m, partial=pilot)
    if not pilot:
        assert pairs == json.loads((OUT / m / "pairs.json").read_text())
    model, tok = policy(m)

    def calc(p, back=True):
        pre = tokenize(tok, prompt(by[p["id"]], raw_mode(m)))
        a, b = [data[p["id"], p[t]]["tokens"] for t in ("pos", "neg")]
        return pair(model, pre, a, b, back)

    return model, calc, pairs


def smoke():
    t = time.time()
    model, calc, pairs = setup("hidden0", 0, True)
    vals = []
    for p in pairs[:4]:
        base = calc(p)
        g = flat_grad(model)
        size = norm(g).item()
        assert size > 0 and math.isfinite(size)
        params = list(model.parameters())
        before = torch.nn.utils.parameters_to_vector(params).detach()
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            torch.nn.utils.vector_to_parameters(before + g * (STEP / size), params)
            after = calc(p, False)
            torch.nn.utils.vector_to_parameters(before, params)
            restored = calc(p, False)
        print(
            "SMOKE",
            p,
            base,
            after,
            restored,
            size,
            (after - base) / size / STEP,
            time.time() - t,
            flush=True,
        )
        assert abs(restored - base) < 1e-5 and after > base
        vals.append((after - base) / size / STEP)
        del g, before
    assert len(vals) == 4
    print("OK", torch.cuda.max_memory_allocated() / 2**30)


def run(m):
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
    assert dist.get_world_size() == 8
    model, calc, pairs = setup(m, rank, False)
    params = list(model.parameters())
    n = sum(p.numel() for p in params)
    assert n == 1720574976
    src = [p for p in pairs if p["split"] == "train"]
    test = [p for p in pairs if p["split"] == "eval"]
    assert not {p["id"] for p in src} & {p["id"] for p in test}
    contrast = ("literal", "partial") if m == "visible200" else ("partial", "all")
    sets = {c: {p["id"] for p in src if p["label"] == c} for c in classes}
    common = sets[contrast[0]] & sets[contrast[1]]
    sums = {c: torch.zeros(n, device="cuda") for c in classes if sets[c]}
    if common:
        sums["paired"] = torch.zeros(n, device="cuda")
    metadata = []
    for j, p in enumerate(src[rank::8]):
        b = calc(p)
        g = flat_grad(model)
        model.zero_grad(set_to_none=True)
        size = norm(g).item()
        assert math.isfinite(size) and math.isfinite(b) and size > 0
        g.div_(size)
        c = p["label"]
        sums[c].add_(g)
        if p["id"] in common and c in contrast:
            sums["paired"].add_(g, alpha=1 if c == contrast[0] else -1)
        metadata.append(dict(**p, base=b, norm=size))
        del g
        if j % 10 == 0:
            print("SOURCE", m, rank, j + 1, len(src[rank::8]), flush=True)
    save(OUT / m / f"source-{rank}.json", metadata)
    scale = {}
    for c, v in sums.items():
        dist.all_reduce(v)
        v.div_(len(common) if c == "paired" else len(sets[c]))
        scale[c] = norm(v).item()
        assert scale[c] > 0 and math.isfinite(scale[c])
    if rank == 0:
        save(
            OUT / m / "scale.json",
            dict(
                source={k: len(v) for k, v in sets.items()},
                contrast=contrast,
                common=sorted(common),
                norms=scale,
                step=STEP,
            ),
        )
    measurements = []
    for p in test[rank::8]:
        b = calc(p)
        g = flat_grad(model)
        model.zero_grad(set_to_none=True)
        size = norm(g).item()
        assert math.isfinite(size) and math.isfinite(b) and size > 0
        measurements.append(
            dict(
                **p,
                base=b,
                norm=size,
                mean_cos={k: dot(g, v).item() / size for k, v in sums.items()},
                delta={},
            )
        )
        del g
    original = torch.nn.utils.parameters_to_vector(params).detach()
    with torch.no_grad():
        for c, v in sums.items():
            perturbed = original.add(v, alpha=STEP / scale[c])
            torch.nn.utils.vector_to_parameters(perturbed, params)
            for p, r in zip(test[rank::8], measurements, strict=True):
                new = calc(p, False)
                assert math.isfinite(new)
                r["delta"][c] = new - r["base"]
            torch.nn.utils.vector_to_parameters(original, params)
            del perturbed
        if measurements:
            assert abs(calc(test[rank], False) - measurements[0]["base"]) < 1e-5
    save(OUT / m / f"target-{rank}.json", measurements)
    dist.barrier()
    print(
        "DONE",
        m,
        rank,
        len(measurements),
        torch.cuda.max_memory_allocated() / 2**30,
        flush=True,
    )
    dist.destroy_process_group()


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    if sys.argv[1] == "smoke":
        smoke()
    else:
        run(sys.argv[1])
