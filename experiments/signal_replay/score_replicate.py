"""Independent seed manifests for the locked 2x2 scoring experiment.

The original trainer reads a seed-42 manifest for W, U and M. This entry
point supplies a seed-specific verifier for those same four scoring rules.
The frozen seed-42 module files, sampler and optimizer remain unchanged.
"""

import argparse
import os
from pathlib import Path
from collections import Counter
from experiments.rule_pairs.design import order, verify as check_order
from factorial import CELLS, MANIFEST, exhaustive
from freeze import (
    CACHE,
    HERE,
    ORIGINAL,
    OUT,
    PLAN,
    PREFIX,
    RAW,
    RUNS,
    SEED,
    SOURCE,
    TAG,
    original,
    load,
)
from selection import FIRST, LAST, BATCH, jsonl, save, read, sha, records, validate

BASE = HERE / "protocol/01-s42.json"
STUDY = HERE / "protocol/SCORING_REPLICATION_zh.md"
PILOT = RUNS / "p0-codecontests-replay-01-s42"
DEST = HERE / f"results/factorial-{SEED}"
SEEDS = (142, 242)
ARMS = "SWUM"


def identity():
    assert SEED in SEEDS and TAG == "score" and Path(os.environ["OUT"]).resolve() == OUT
    assert read(MANIFEST)["pilot"] == sha(BASE) == sha(PILOT / "plan.json")
    config = read(BASE)
    assert (
        config["source_raw_sha256"] == RAW == read(PREFIX / "A/model-300.json")["raw"]
    )
    assert config["source_meta_sha256"] == sha(PREFIX / "A/model-300.json")
    assert config["train_sha256"] == sha(SOURCE / "train.jsonl")
    assert (
        config["original_plan_sha256"] == sha(PREFIX / "plan.json")
        and read(PREFIX / "plan.json") == ORIGINAL
    )
    assert sha(PILOT / "bank.jsonl") == config["bank_sha256"]
    scripts = dict(read(MANIFEST)["scripts"])
    for script in ("score_replicate.py", "evaluate.py"):
        scripts[script] = sha(HERE / script)
    assert all(sha(HERE / k) == h for k, h in scripts.items())
    assert list(sorted(CELLS)) == list(sorted(ARMS))
    return dict(
        seed=SEED,
        source=RAW,
        first_step=FIRST,
        last_step=LAST,
        protocol=sha(STUDY),
        design=sha(MANIFEST),
        seed42=sha(BASE),
        cells={k: list(v) for k, v in CELLS.items()},
        scripts=scripts,
    )


def assign_schedule():
    pool, schedule = original()
    start = (FIRST - 1) * BATCH
    fresh = order(list(pool), seed=SEED)
    schedule[start:] = fresh[start:]
    check_order(schedule, list(pool))
    ct = Counter((r["id"], r["show"]) for r in schedule[start:])
    assert len(ct) == 800 and set(ct.values()) == {4}
    return schedule


def declaration():
    manifest = identity()
    config = read(BASE)
    config.update(
        **{k: v for k, v in manifest.items() if k != "source"},
        schedule_sha256=sha(OUT / "schedule.jsonl"),
        shared_301_sha256="Generated once by S and reused by all cells. Verify the identical observations.",
        reward="W displayed, U both on full displayed ties, M both on other groups, S both.",
        gate="No replay or reserved confirmation data in this follow-up.",
        primary="S-W and two switch main effects on 77 confirmed copies and 800 prompt suite scores.",
        comparisons=[
            "S-W",
            "U-W",
            "S-M",
            "full",
            "M-W",
            "S-U",
            "other",
            "interaction",
            "U-M",
        ],
        secondary="See SCORING_REPLICATION_zh.md. Keep 214 and 256 development panels separate.",
        arms={k: list(CELLS[k]) for k in ARMS},
        quota=0,
        replay_weight=0.0,
        selection="No archived programs selected, log only the overlap.",
        supervision="No historical examples contribute to the gradient.",
    )
    return config


def prepare():
    identity()
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    assert sha(PREFIX / "A/model-300.zst") == read(BASE)["source_sha256"]
    for arm in ARMS:
        (OUT / arm).mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(exist_ok=True, parents=True, mode=0o700)
    link = Path(os.environ["WORK"]) / OUT.name
    if not link.is_symlink():
        link.symlink_to(CACHE, target_is_directory=True)
    assert link.resolve() == CACHE
    jsonl(OUT / "bank.jsonl", records(PILOT / "bank.jsonl"))
    assert sha(OUT / "bank.jsonl") == read(BASE)["bank_sha256"]
    jsonl(OUT / "schedule.jsonl", assign_schedule())
    config = declaration()
    save(PLAN, config, freeze=True)
    save(OUT / "plan.json", config, freeze=True)
    print("prepared", SEED, sha(PLAN), config["schedule_sha256"], flush=True)


def verify():
    config = declaration()
    assert read(OUT / "plan.json") == read(PLAN) == config
    assert sha(PLAN) == sha(OUT / "plan.json")
    plan, pool, schedule, bank = load()
    assert plan == config and schedule == assign_schedule()
    assert plan["quota"] == plan["replay_weight"] == 0
    assert len(bank) == 420 and len(pool) == 400
    return config


def verify_shared():
    cfg = verify()
    path = OUT / "shared-301.jsonl"
    assert sha(path) == sha(OUT / "S/batch-301.jsonl")
    rows = records(path)
    schedule = records(OUT / "schedule.jsonl")
    validate(rows, schedule[300 * BATCH : 301 * BATCH], SEED, FIRST)
    return dict(
        seed=SEED,
        plan=sha(PLAN),
        shared=sha(path),
        source=cfg["source_raw_sha256"],
        protocol=sha(STUDY),
        cells=cfg["cells"],
    )


def train(arm):
    import train_replay

    verify()
    assert arm in ARMS and SEED in SEEDS
    # The dependency is the plan verifier only. Reuse the exact hashed
    # seed-42 trainer, including generation, reward assignment and snapshot.
    if arm != "S":
        train_replay.verify_controls = verify_shared
    train_replay.train(arm)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["prepare", "verify", "train"])
    ap.add_argument("cell", nargs="?", choices=list(ARMS))
    args = ap.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "verify":
        verify()
        exhaustive()
        print(SEED, "verified", sha(PLAN))
    else:
        train(args.cell)
