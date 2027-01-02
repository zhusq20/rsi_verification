"""Freeze the prefix, exact-prompt bank and paired continuation schedule on CPU."""

import os
from pathlib import Path
from selection import (
    ARMS,
    FIRST,
    LAST,
    QUOTA,
    BATCH,
    DRAWS,
    history,
    jsonl,
    key,
    read,
    records,
    save,
    sha,
    strict_score,
    validate,
)
from experiments.rule_pairs.design import order, present, verify

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P0 = HERE.parent / "p0_codecontests"
RUNS = ROOT / "runs/full_rl"
PREFIX = RUNS / "p0-codecontests-01"
SOURCE = RUNS / "rule-pairs-400"
SEED = int(os.environ.get("REPLAY_SEED", "42"))
TAG = os.environ.get("REPLAY_TAG", "01")
OUT = RUNS / f"p0-codecontests-replay-{TAG}-s{SEED}"
CACHE = Path("/dev/shm/rsi_partial") / OUT.name
PLAN = HERE / "protocol" / f"{TAG}-s{SEED}.json"
ORIGINAL = read(P0 / "plan.json")
RAW = "4b8dff693045fcd7b1afbf4750d88b70f37cc114af7582d266f81553d9fa013a"
META = "54789eea0e00ab92c03d5dec0f407a984c819e9a7588ed3892cadd9e742779ef"
PACKED = "ea4e3ddc2781cbaf2cd16ad2e836b9ff34e3d64c8f3d1bfd6fae6349788cf22d"


def original():
    for name in ("train.jsonl", "schedule.jsonl"):
        assert sha(SOURCE / name) == ORIGINAL["files"][name]
    pool = {q["id"]: q for q in records(SOURCE / "train.jsonl")}
    schedule = records(SOURCE / "schedule.jsonl")
    verify(schedule, list(pool))
    return pool, schedule


def batch(schedule, step):
    return schedule[(step - 1) * BATCH : step * BATCH]


def source_rows(schedule, step, arm="A", folder=PREFIX, seed=42):
    folder = folder / arm
    path = folder / f"batch-{step}.jsonl"
    info = read(folder / f"step-{step}.json")
    assert sha(path) == info["batch_sha"] and (info["arm"], info["step"]) == (arm, step)
    rows = records(path)
    validate(rows, batch(schedule, step), seed, step)
    if arm == "A":
        assert all(r["reward"] == int(r["tests"][0] == "pass") for r in rows)
    return rows


def prepare():
    assert Path(os.environ["OUT"]).resolve() == OUT and SEED > 0
    assert read(PREFIX / "plan.json") == ORIGINAL
    assert (
        sha(PREFIX / "A/model-300.json")
        == META
        == read(PREFIX / "A/verified-300.json")["meta"]
    )
    assert sha(PREFIX / "A/model-300.zst") == PACKED
    assert read(PREFIX / "A/model-300.json")["raw"] == RAW
    pool, schedule = original()
    bank = history((s, source_rows(schedule, s)) for s in range(201, FIRST))
    if SEED != 42:
        schedule[300 * BATCH :] = order(list(pool), seed=SEED)[300 * BATCH :]
        verify(schedule, list(pool))
    assert len(pool) == 400 and all(
        present(pool[k], j, j)["show"] == j for k, j in bank
    )
    for arm in ARMS:
        (OUT / arm).mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(exist_ok=True, parents=True, mode=0o700)
    link = Path(os.environ["WORK"]) / OUT.name
    if not link.is_symlink():
        link.symlink_to(CACHE, target_is_directory=True)
    assert link.resolve() == CACHE
    jsonl(OUT / "bank.jsonl", bank.values())
    jsonl(OUT / "schedule.jsonl", schedule)
    # All three seed-42 branches start with the actual pre-update A-301 outputs.
    # Drop old advantages and recompute joint scores before sharing.
    if SEED == 42:
        first = source_rows(schedule, FIRST)
        assert (
            sha(PREFIX / "A/batch-301.jsonl")
            == "b61027d073783428016a3de1f69169fc6d2d9c407d14854e10bb6bf3329b7e28"
        )
        strict_score(first)
        jsonl(OUT / "shared-301.jsonl", first)
    config = dict(
        model="Qwen3-1.7B",
        source="p0-codecontests-01/A/model-300.zst",
        source_raw_sha256=RAW,
        source_meta_sha256=META,
        source_sha256=PACKED,
        original_plan_sha256=sha(PREFIX / "plan.json"),
        train_sha256=sha(SOURCE / "train.jsonl"),
        history="A 201-300, earliest double pass per (id, shown example), slot breaks ties. Frozen.",
        bank_sha256=sha(OUT / "bank.jsonl"),
        bank_size=len(bank),
        bank_tasks=len({k[0] for k in bank}),
        schedule_sha256=sha(OUT / "schedule.jsonl"),
        seed=SEED,
        first=FIRST,
        last=LAST,
        questions=BATCH,
        answers=DRAWS,
        limit=2048,
        temperature=0.75,
        sampling="seed * 1000000 + step * 128 + index. Shared step 301 then on policy.",
        shared_301_sha256=sha(OUT / "shared-301.jsonl")
        if SEED == 42
        else "generated once by S",
        reward="both training tests passed",
        algorithm="GRPO, one step per batch, sample SD + 1e-6",
        optimizer="fresh FP32 AdamW, BF16 weights, full parameters, clip 1, weight decay 0",
        lr=1e-6,
        quota=QUOTA,
        replay_weight=QUOTA / BATCH,
        replay_temperature=1.0,
        supervision="mean response NLL with stop, average over selected examples, separate from GRPO",
        arms=dict(
            S="strict only",
            R="strict + uniform prompts without replacement",
            T="strict + prioritize all shown passes and zero joint passes, uniform fallback",
        ),
        selection="shuffle sorted keys by Random('replay-v1/{seed}/{step}'), stable priority sort for T",
        endpoint=400,
        primary="T minus R, all tests passed on 214 original complete prompts, greedy once, invalid or truncated counts as failure",
        comparisons=["T-S", "R-S", "S-A300", "R-A300", "T-A300"],
        secondary="public and hidden passes, invalid, cutoff, length. Both prompt versions of 77: confirmed copying, persistence among 25, onset among 52, one-sided literal prints, paired validity. Report 256 prior B/D panel separately.",
        eval_sha256={k: ORIGINAL["files"][k] for k in ("eval.jsonl", "original.jsonl")},
        supplementary_sha256=read(P0 / "bd_replications/fresh.json")["panel_sha"],
        decode="full unpadded prefill, greedy limit 4096 with stop, P0 decoder and order",
        uncertainty="20000 paired question bootstrap draws, percentile 95%, seed 42200. Conditional on trained models.",
        gate="Pilot only. If <=100 of 200 T slots hit, diagnose coverage before replication. Use no reserved confirmation data for selection.",
    )
    save(PLAN, config, freeze=True)
    save(OUT / "plan.json", config, freeze=True)
    assert sha(PLAN) == sha(OUT / "plan.json")
    print(
        "Prepared",
        OUT,
        "bank",
        len(bank),
        "tasks",
        config["bank_tasks"],
        "plan",
        sha(PLAN),
    )


def load():
    plan = read(PLAN)
    assert sha(PLAN) == sha(OUT / "plan.json") and SEED == plan["seed"]
    assert sha(OUT / "bank.jsonl") == plan["bank_sha256"]
    assert sha(OUT / "schedule.jsonl") == plan["schedule_sha256"]
    assert sha(SOURCE / "train.jsonl") == plan["train_sha256"]
    pool = {q["id"]: q for q in records(SOURCE / "train.jsonl")}
    schedule = records(OUT / "schedule.jsonl")
    bank = {key(r): r for r in records(OUT / "bank.jsonl")}
    assert len(bank) == plan["bank_size"] and all(
        r["step"] < FIRST for r in bank.values()
    )
    verify(schedule, list(pool))
    return plan, pool, schedule, bank


if __name__ == "__main__":
    prepare()
