"""Pair the two selectors on S with independent, contemporaneous candidate draws."""

import argparse
import os
import subprocess
import time

from freeze import OUT, PLAN, HERE, CACHE, P0, PREFIX, SEED, load, batch, present
from local_update import raw_hash
from resample import generate
from selection import FIRST, LAST, records, read, save, key, select, sha, validate

FOLDER = OUT / "resample/slots"
DESIGN = HERE / "protocol/INCREMENTAL_zh.md"
CONFIG = HERE / "protocol/slot-draw-42.json"
DEST = HERE / "results/incremental"
STREAM = 1142000000
SAMPLES = 3


def queries(rows, bank, step):
    chosen = {m: select(m, bank, rows, SEED, step)["selected"] for m in "RT"}
    ordered = sorted(set(key(r) for ls in chosen.values() for r in ls))
    assert 2 <= len(ordered) <= 4
    return chosen, [q for q in ordered for _ in range(SAMPLES)]


def prepared():
    assert SEED == 42 and sha(PLAN) == sha(OUT / "plan.json")
    assert sha(OUT / "bank.jsonl") == read(PLAN)["bank_sha256"]
    _, _, schedule, bank = load()
    roster = []
    for step in range(FIRST, LAST + 1):
        src = OUT / f"S/batch-{step}.jsonl"
        ref = read(OUT / f"S/step-{step}.json")
        assert sha(src) == ref["batch_sha"]
        rows = records(src)
        validate(rows, batch(schedule, step), SEED, step)
        choices, prompts = queries(rows, bank, step)
        assert [key(x) for x in choices["R"]] == [
            key(x) for x in read(OUT / f"R/step-{step}.json")["replay"]["selected"]
        ]
        roster.append(
            dict(
                step=step,
                batch=ref["batch_sha"],
                cells=choices,
                samples=4 * len(prompts),
                inputs=[list(q) for q in prompts],
            )
        )
    return dict(
        seed=SEED,
        stream=STREAM,
        repeats=SAMPLES,
        protocol=sha(DESIGN),
        plan=sha(PLAN),
        baseline=sha(OUT / "S/model-400.json"),
        roster=roster,
        scripts={
            k: sha(HERE / k)
            for k in (
                "slot_draw.py",
                "resample.py",
                "objective.py",
                "selection.py",
                "freeze.py",
            )
        },
    )


def run():
    assert os.environ["REPLAY_GPU_RUN"] and os.environ["CUDA_VISIBLE_DEVICES"].isdigit()
    import torch
    import torch.distributed as dist
    from objective import update
    from rollout import prompt
    from slime_hidden import SlimePolicy, policy_loss
    from weights import restore

    plan, pool, schedule, bank = load()
    assert read(OUT / "S/complete.json")["step"] == LAST
    manifest = read(CONFIG)
    assert manifest == prepared() and os.environ["FLASH_ATTENTION_DETERMINISTIC"] == "1"
    FOLDER.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(0)
    assert torch.cuda.device_count() == 1
    torch.manual_seed(SEED)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{CACHE}/slot-draw-{os.getpid()}",
        rank=0,
        world_size=1,
    )
    judge = subprocess.Popen(
        ["/opt/conda/bin/python", "-B", str(P0 / "judge_pair.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
    )
    assert judge.stdout.readline().strip() == "READY"
    policy = SlimePolicy(
        0,
        plan["questions"],
        nccl_port=31701 + int(os.environ["CUDA_VISIBLE_DEVICES"]),
        seed=SEED,
    )
    hashes = []
    n = 0
    try:
        initial = restore("A", FIRST - 1, source=PREFIX)
        policy.model.load_state_dict(initial, strict=True)
        del initial
        master = [
            torch.nn.Parameter(p.detach().float()) for p in policy.model.parameters()
        ]
        opt = torch.optim.AdamW(master, lr=plan["lr"], weight_decay=0.0, fused=True)
        for step, entry in enumerate(manifest["roster"], FIRST):
            start = time.monotonic()
            orig = OUT / f"S/batch-{step}.jsonl"
            ref = read(OUT / f"S/step-{step}.json")
            assert (
                sha(orig) == ref["batch_sha"] == entry["batch"]
                and entry["step"] == step
            )
            rows = records(orig)
            qs = batch(schedule, step)
            validate(rows, qs, SEED, step)
            chosen, prompts = queries(rows, bank, step)
            assert entry["cells"] == chosen and entry["inputs"] == [
                list(q) for q in prompts
            ]
            if not (FOLDER / f"repeat-{step}.jsonl").exists():
                policy.sync()
            h = generate(
                policy,
                judge,
                step,
                "repeat",
                prompts,
                pool,
                stream=STREAM,
                folder=FOLDER,
            )
            inputs = {
                k: prompt(policy.tok, present(pool[k], j, j)) for k, j in map(key, qs)
            }
            stats = update(
                policy.model,
                inputs,
                rows,
                [],
                master,
                opt,
                policy_loss,
                plan["replay_weight"],
            )
            assert stats == ref["update"]
            meta = FOLDER / f"step-{step}.json"
            save(
                meta,
                dict(
                    step=step,
                    source=entry["batch"],
                    manifest=sha(CONFIG),
                    samples=h,
                    stats=stats,
                ),
                freeze=True,
            )
            hashes.append(sha(meta))
            n += entry["samples"]
            print("slot draws", step, n, round(time.monotonic() - start, 2), flush=True)
        assert len(hashes) == 100
        expected = read(OUT / "S/model-400.json")
        actual = raw_hash(policy.model, expected)
        assert actual == expected["raw"]
    finally:
        judge.stdin.close()
        judge.wait(timeout=60)
        policy.engine.shutdown()
        dist.destroy_process_group()
    assert judge.returncode == 0
    save(
        FOLDER / "summary.json",
        dict(manifest=sha(CONFIG), steps=hashes, samples=n, raw=actual, exact=True),
        freeze=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("run", "verify", "prepare"))
    args = p.parse_args()
    if args.action == "run":
        run()
    else:
        assert not os.environ["CUDA_VISIBLE_DEVICES"]
        design = prepared()
        if args.action == "prepare":
            save(CONFIG, design, freeze=True)
        assert read(CONFIG) == design
        print(sum(r["samples"] for r in design["roster"]), "samples", sha(CONFIG))
