"""Measure answer availability from seven fixed checkpoints on 800 training prompts."""

import argparse
import hashlib
import os
import time
from pathlib import Path

from freeze import CACHE, HERE, OUT, PLAN, PREFIX, SEED, ROOT, original, present
from local_update import raw_hash
from selection import STOPS, jsonl, read, records, save, sha
from stochastic import (
    checkpoint,
    ancestor,
    expected as later_hash,
    fingerprint,
    CONFIG as DEV_CONFIG,
)

SPEC = HERE / "protocol/AVAILABILITY_zh.md"
PLAN_DRAWS = HERE / "protocol/availability-42.json"
PATHS = HERE / "results/tracked/pilot/paths.csv"
HISTORY = HERE / "results/tracked/history/tasks.csv"
FOLDER = OUT / "availability"
DEST = HERE / "results/availability"
MODELS = ("A0", "A200", "A300", "W", "S", "R", "T")
N = 16
WIDTH = 8
PARTS = 100
STREAM = 1_342_000_000


def questions():
    pool, _ = original()
    qs = []
    for k in sorted(pool):
        for j in (0, 1):
            q = present(pool[k], j, j)
            qs.append(dict(id=f"{k}-{j}", prompt=q["prompt"], examples=q["examples"]))
    assert len(qs) == WIDTH * PARTS == 800
    return qs


def base_hash():
    from weights import reference

    h = hashlib.sha256()
    names = []
    for k, value in reference():
        names.append(k)
        h.update(value)
    assert names == read(PREFIX / "A/model-300.json")["names"]
    return h.hexdigest()


def metadata():
    assert SEED == 42 and sha(PLAN) == sha(OUT / "plan.json")
    dev = read(DEV_CONFIG)
    assert dev["plan"] == sha(PLAN)
    assert sha(PATHS) == read(PATHS.parent / "report.json")["tables"]["paths.csv"]
    assert sha(HISTORY) == read(HISTORY.parent / "report.json")["outputs"]["tasks.csv"]
    models = {}
    for name in MODELS[1:]:
        if name == "A200":
            digest = dev["models"][name]
        else:
            home, arm, step = checkpoint(name)
            digest = sha(home / arm / f"model-{step}.json")
            assert digest == dev["models"][name]
        models[name] = dict(file=digest, raw=later_hash(name))
    files = [
        HERE / "availability_draws.py",
        HERE / "stochastic.py",
        HERE / "selection.py",
        HERE / "local_update.py",
        ROOT / "experiments/rule_pairs/design.py",
        ROOT / "experiments/full_rl/rollout.py",
        ROOT / "experiments/feedback_rl/sample.py",
        ROOT / "experiments/hidden_rl/slime_hidden.py",
        ROOT / "experiments/partial_rl/weights.py",
    ]
    qs = questions()
    return dict(
        protocol=sha(SPEC),
        plan=sha(PLAN),
        strata=sha(PATHS),
        history=sha(HISTORY),
        archive=sha(DEV_CONFIG),
        later=models,
        order=list(MODELS),
        visible=fingerprint(qs),
        ids=[q["id"] for q in qs],
        n=N,
        answers=N * len(qs) * len(MODELS),
        first=STREAM,
        width=WIDTH,
        scripts={str(p.relative_to(ROOT)): sha(p) for p in files},
    )


def sources():
    home = Path(os.environ["MODEL"])
    files = [*sorted(home.glob("model-*.safetensors")), *sorted(home.glob("*.json"))]
    return {p.name: sha(p) for p in files}


def preflight(prepare):
    from transformers import AutoTokenizer
    from rollout import prompt

    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    cfg = metadata()
    assert sha(ancestor()) == cfg["later"]["A200"]["file"]
    tok = AutoTokenizer.from_pretrained(os.environ["MODEL"])
    qs = questions()
    lengths = [len(prompt(tok, q)) for q in qs]
    assert max(lengths) + 2048 <= 4096 and cfg["answers"] == 89600
    cfg.update(lengths=lengths, release=sources(), release_raw=base_hash())
    if prepare:
        save(PLAN_DRAWS, cfg, freeze=True)
    assert read(PLAN_DRAWS) == cfg
    print("availability", max(lengths), cfg["answers"], sha(PLAN_DRAWS), flush=True)


def validate(rs, j, qs):
    assert len(rs) == WIDTH * N and 0 <= j < PARTS
    for i, r in enumerate(rs):
        assert r["id"] == qs[j * WIDTH + i // N]["id"]
        assert r["seed"] == STREAM + j * WIDTH * N + i and r["slot"] == i % N
        t = r["tokens"]
        assert 0 < len(t) <= 2048
        assert bool(r["stopped"]) == (t[-1] in STOPS)
        assert set(t[:-1]).isdisjoint(STOPS) and (r["stopped"] or len(t) == 2048)
        assert isinstance(r["response"], str)


def signature(m, cfg):
    return dict(
        model=m,
        manifest=sha(PLAN_DRAWS),
        raw=cfg["release_raw"] if m == "A0" else cfg["later"][m]["raw"],
    )


def generate(model, cfg, policy, qs):
    import torch
    from sample import sample
    from weights import restore

    folder = FOLDER / model
    folder.mkdir(exist_ok=True, parents=True)
    proof = signature(model, cfg)
    save(folder / "identity.json", proof, freeze=True)
    done = folder / "summary.json"
    if not done.exists():
        # The released policy is always the first checkpoint in a fresh process.
        if model != "A0":
            if model == "A200":
                start = torch.load(
                    ancestor(), map_location="cpu", weights_only=True, mmap=True
                )
            else:
                home, arm, step = checkpoint(model)
                start = restore(arm, step, source=home)
            policy.model.load_state_dict(start, strict=True)
            del start
        assert raw_hash(policy.model, read(PREFIX / "A/model-300.json")) == proof["raw"]
        policy.sync()
    files = []
    for j in range(PARTS):
        t = time.monotonic()
        file = folder / f"gen-{j}.jsonl"
        if not file.exists():
            assert not done.exists()
            part = qs[j * WIDTH : (j + 1) * WIDTH]
            results = sample(policy, part, N, STREAM + j * WIDTH * N)
            validate(results, j, qs)
            jsonl(file, results)
            print(
                "availability",
                model,
                j + 1,
                PARTS,
                round(time.monotonic() - t, 2),
                flush=True,
            )
        rs = records(file)
        validate(rs, j, qs)
        assert all(
            policy.tok.decode(r["tokens"], skip_special_tokens=True) == r["response"]
            for r in rs
        )
        files.append(sha(file))
    save(done, dict(**proof, files=files, count=len(qs) * N), freeze=True)
    return sha(done)


def run():
    import torch
    import torch.distributed as dist
    from rollout import prompt
    from slime_hidden import SlimePolicy

    assert os.environ["REPLAY_GPU_RUN"] and os.environ["CUDA_VISIBLE_DEVICES"] in (
        "6",
        "7",
    )
    assert os.environ["FLASH_ATTENTION_DETERMINISTIC"] == "1"
    cfg = read(PLAN_DRAWS)
    assert (
        all(cfg[k] == v for k, v in metadata().items()) and cfg["release"] == sources()
    )
    qs = questions()
    torch.cuda.set_device(0)
    assert torch.cuda.device_count() == 1
    torch.manual_seed(SEED)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{CACHE}/availability-{os.getpid()}",
        rank=0,
        world_size=1,
    )
    policy = SlimePolicy(
        0, 32, nccl_port=31901 + int(os.environ["CUDA_VISIBLE_DEVICES"]), seed=SEED
    )
    try:
        assert [len(prompt(policy.tok, q)) for q in qs] == cfg["lengths"]
        hashes = {m: generate(m, cfg, policy, qs) for m in MODELS}
    finally:
        policy.engine.shutdown()
        dist.destroy_process_group()
    save(
        FOLDER / "summary.json",
        dict(manifest=sha(PLAN_DRAWS), models=hashes, count=cfg["answers"]),
        freeze=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "verify", "run"))
    args = p.parse_args()
    if args.action == "run":
        run()
    else:
        preflight(args.action == "prepare")
