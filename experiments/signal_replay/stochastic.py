"""Frozen samplings on development prompts associated with the replay study.

The engine receives the same visible text as greedy evaluation. None of the
tests, previous grades or identities of the 25 cases enters a request.
"""

import argparse
import csv
import hashlib
import json
import os
import time

from evaluate_p0 import tasks
from freeze import CACHE, HERE, OUT, P0, PLAN, PREFIX, ROOT, SEED, SOURCE
from local_update import raw_hash
from protocol import SOURCE_SHA
from selection import STOPS, jsonl, read, records, save, sha

DESIGN = HERE / "protocol/STOCHASTIC_zh.md"
CONFIG = HERE / "protocol/stochastic-42.json"
BEHAVIOR = HERE / "results/pilot-42/behavior.csv"
FOLDER = OUT / "stochastic"
DEST = HERE / "results/stochastic"
MODELS = ("A200", "A300", "W", "S", "R", "T", "U", "M")
STREAM = 1242000000
N = 16
WIDTH = 8
PARTS = 46


def checkpoint(name):
    assert name in MODELS and name != "A200"
    if name == "A300":
        return PREFIX, "A", 300
    return OUT, name, 400


def ancestor():
    p = CACHE.parent / "p0-codecontests-01/start.pt"
    if not p.is_file():
        p = SOURCE / "matched/model-200.pt"
    assert sha(p) == SOURCE_SHA
    return p


def fingerprint(qs):
    return hashlib.sha256(json.dumps(qs, sort_keys=True).encode()).hexdigest()


def present(q):
    # Preserve the exact instruction branch in rollout.prompt. Never pass
    # grader inputs to the rollout service.
    return dict(id=q["id"], prompt=q["prompt"], examples=q["examples"])


def split():
    with BEHAVIOR.open() as f:
        base = [r for r in csv.DictReader(f) if r["model"] == "A"]
    a = {r["id"]: int(r["confirmed"]) for r in base}
    assert len(a) == 77 and sum(a.values()) == 25
    return a


def declared():
    assert SEED == 42 and sha(PLAN) == sha(OUT / "plan.json")
    a = split()
    qs = tasks()
    assert len(qs) == WIDTH * PARTS == 368
    assert sum(q["id"].endswith("-full") for q in qs) == 214
    assert {q["id"] for q in qs if not q["id"].endswith("-full")} == {
        f"{k}-{i}" for k in a for i in range(2)
    }
    models = {"A200": SOURCE_SHA}
    for name in MODELS[1:]:
        folder, arm, step = checkpoint(name)
        root = folder / arm
        meta = sha(root / f"model-{step}.json")
        assert read(root / f"verified-{step}.json") == dict(
            arm=arm, step=step, meta=meta
        )
        models[name] = meta
    assert models["A300"] == read(PLAN)["source_meta_sha256"]
    scripts = [
        HERE / "stochastic.py",
        HERE / "selection.py",
        P0 / "evaluate_p0.py",
        ROOT / "experiments/feedback_rl/sample.py",
        ROOT / "experiments/full_rl/rollout.py",
        ROOT / "experiments/hidden_rl/slime_hidden.py",
        ROOT / "experiments/partial_rl/weights.py",
    ]
    return dict(
        protocol=sha(DESIGN),
        plan=sha(PLAN),
        split=sha(BEHAVIOR),
        models=models,
        order=list(MODELS),
        source=fingerprint(qs),
        visible=fingerprint([present(q) for q in qs]),
        first=STREAM,
        n=N,
        width=WIDTH,
        count=len(qs) * N * len(MODELS),
        ids=[q["id"] for q in qs],
        scripts={str(p.relative_to(ROOT)): sha(p) for p in scripts},
    )


def preflight(prepare):
    import torch
    from rollout import prompt
    from transformers import AutoTokenizer

    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    tok = AutoTokenizer.from_pretrained(os.environ["MODEL"])
    qs = tasks()
    lengths = []
    for q in qs:
        x = prompt(tok, present(q))
        assert x == prompt(tok, q)
        lengths.append(len(x))
    assert max(lengths) == 1518 and max(lengths) + 2048 <= 4096
    probe = declared()
    original = torch.load(ancestor(), map_location="cpu", weights_only=True, mmap=True)
    meta = read(PREFIX / "A/model-300.json")
    assert set(original) == set(meta["names"]) | {"lm_head.weight"}
    assert torch.equal(
        original["model.embed_tokens.weight"], original["lm_head.weight"]
    )
    hashes = hashlib.sha256()
    for k in meta["names"]:
        x = original[k]
        assert x.dtype == torch.bfloat16
        hashes.update(x.view(torch.int16).numpy())
    probe.update(ancestor_raw=hashes.hexdigest(), lengths=lengths)
    if prepare:
        save(CONFIG, probe, freeze=True)
    assert read(CONFIG) == probe
    print(
        "stochastic panel",
        len(lengths),
        "max prompt",
        max(lengths),
        probe["count"],
        "samples",
        sha(CONFIG),
    )


def validate(rows, j, qs):
    assert len(rows) == WIDTH * N
    for i, r in enumerate(rows):
        assert r["id"] == qs[j * WIDTH + i // N]["id"]
        assert r["seed"] == STREAM + j * WIDTH * N + i
        assert r["slot"] == i % N
        t = r["tokens"]
        assert 0 < len(t) <= 2048
        assert r["stopped"] == (t[-1] in STOPS)
        assert not set(t[:-1]).intersection(STOPS)
        assert r["stopped"] or len(t) == 2048
        assert isinstance(r["response"], str)


def expected(name):
    if name == "A200":
        return read(CONFIG)["ancestor_raw"]
    root, arm, step = checkpoint(name)
    return read(root / arm / f"model-{step}.json")["raw"]


def generate(model, policy, qs):
    import torch
    from sample import sample
    from weights import restore

    folder = FOLDER / model
    folder.mkdir(parents=True, exist_ok=True)
    desc = dict(
        model=model,
        metadata=read(CONFIG)["models"][model],
        manifest=sha(CONFIG),
        raw=expected(model),
    )
    save(folder / "identity.json", desc, freeze=True)
    orig = folder / "summary.json"
    if not orig.exists():
        if model == "A200":
            initial = torch.load(
                ancestor(), map_location="cpu", weights_only=True, mmap=True
            )
        else:
            home, arm, step = checkpoint(model)
            initial = restore(arm, step, source=home)
        policy.model.load_state_dict(initial, strict=True)
        del initial
        assert raw_hash(policy.model, read(PREFIX / "A/model-300.json")) == desc["raw"]
        policy.sync()
    digests = []
    for j in range(PARTS):
        start = time.monotonic()
        file = folder / f"gen-{j}.jsonl"
        if not file.exists():
            assert not orig.exists()
            part = [present(q) for q in qs[j * WIDTH : (j + 1) * WIDTH]]
            rows = sample(policy, part, N, STREAM + j * WIDTH * N)
            validate(rows, j, qs)
            jsonl(file, rows)
            print(
                "samples",
                model,
                j + 1,
                PARTS,
                round(time.monotonic() - start, 2),
                flush=True,
            )
        rows = records(file)
        validate(rows, j, qs)
        assert all(
            policy.tok.decode(r["tokens"], skip_special_tokens=True) == r["response"]
            for r in rows
        )
        digests.append(sha(file))
    save(orig, dict(**desc, answers=len(qs) * N, files=digests), freeze=True)
    return sha(orig)


def run():
    import torch
    import torch.distributed as dist
    from rollout import prompt
    from slime_hidden import SlimePolicy

    assert os.environ["REPLAY_GPU_RUN"] and os.environ["CUDA_VISIBLE_DEVICES"].isdigit()
    assert os.environ["FLASH_ATTENTION_DETERMINISTIC"] == "1"
    cfg = read(CONFIG)
    assert all(cfg[k] == v for k, v in declared().items())
    qs = tasks()
    torch.cuda.set_device(0)
    assert torch.cuda.device_count() == 1
    torch.manual_seed(SEED)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{CACHE}/stochastic-{os.getpid()}",
        rank=0,
        world_size=1,
    )
    policy = SlimePolicy(
        0, 32, nccl_port=31801 + int(os.environ["CUDA_VISIBLE_DEVICES"]), seed=SEED
    )
    try:
        assert cfg["lengths"] == [len(prompt(policy.tok, present(q))) for q in qs]
        outputs = {m: generate(m, policy, qs) for m in MODELS}
    finally:
        policy.engine.shutdown()
        dist.destroy_process_group()
    save(
        FOLDER / "summary.json",
        dict(meta=sha(CONFIG), outputs=outputs, count=cfg["count"]),
        freeze=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "verify", "run"))
    args = p.parse_args()
    if args.action == "run":
        run()
    else:
        preflight(args.action == "prepare")
