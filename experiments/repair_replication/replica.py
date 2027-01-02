"""Fix the design and verify the paired schedules against the archived D arms."""

from collections import Counter
import os
from pathlib import Path
from freeze import (
    CACHE,
    RUNS,
    SOURCE,
    ORIGINAL,
    P0,
    OUT,
    SEED,
    original,
    order,
    verify,
    batch,
)
from selection import sha, read, save, records, validate

HERE = Path(__file__).resolve().parent
assert SEED in (142, 242) and OUT.name == f"p0-codecontests-replay-repair02-s{SEED}"
assert Path(os.environ["OUT"]) == OUT
BD = RUNS / f"p0-codecontests-bd01-s{SEED}"
PLAN = OUT / "plan.json"
ARMS = ("W", "Skip-S", "SS", "WS")
ENDPOINTS = ARMS[1:]
BASE = RUNS / "p0-codecontests-replay-history01-s42"
RX = RUNS / "p0-codecontests-replay-relapse01-s42"
SHARED = BD / "shared-201.jsonl"
START = CACHE.parent / "p0-codecontests-01/start.pt"
if not START.exists():
    START = SOURCE / "matched/model-200.pt"


def source(arm):
    if arm == "WS":
        assert read(OUT / "W/complete.json")["plan_sha"] == sha(PLAN)
        return OUT, "W", 300
    if arm == "SS":
        return BD, "D", 300
    assert arm in ("W", "Skip-S")
    return SOURCE, "matched", 200


def identity(arm):
    folder, a, n = source(arm)
    if n == 200:
        return dict(
            file="rule-pairs-400/matched/model-200.pt", sha=ORIGINAL["source_sha256"]
        )
    f = folder / a / f"model-{n}.json"
    meta = read(f)
    dig = sha(f)
    assert read(folder / a / f"verified-{n}.json") == dict(arm=a, step=n, meta=dig)
    return dict(file=str(f.relative_to(RUNS)), sha=dig, raw=meta["raw"])


def setup():
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True, mode=0o700)
    link = Path(os.environ["WORK"]) / OUT.name
    if not link.is_symlink():
        link.symlink_to(CACHE, target_is_directory=True)
    assert link.resolve() == CACHE
    for arm in ARMS:
        (OUT / arm).mkdir(exist_ok=True)
        (CACHE / arm).mkdir(exist_ok=True)
    pool, sched = original()
    bd = read(BD / "plan.json")
    assert bd == read(P0 / f"bd_replications/seed-{SEED}.json")
    assert sha(START) == bd["source_sha256"] == ORIGINAL["source_sha256"]
    assert sha(BD / "schedule.jsonl") == bd["continuation_schedule_sha256"]
    sched[6400:] = order(list(pool), seed=SEED)[6400:]
    assert records(BD / "schedule.jsonl") == sched
    verify(sched, list(pool))
    for start in [6400, 9600]:
        counts = Counter((q["id"], q["show"]) for q in sched[start : start + 3200])
        assert len(counts) == 800 and set(counts.values()) == {4}
    shared = records(SHARED)
    validate(shared, batch(sched, 201), SEED, 201)
    assert sha(BD / "D/batch-201.jsonl") == read(BD / "D/step-201.json")["batch_sha"]
    assert all(
        all(row[k] == a[k] for k in row)
        for row, a in zip(shared, records(BD / "D/batch-201.jsonl"), strict=True)
    )
    assert sha(BD / "D/model-300.zst") == read(BD / "D/model-300.json")["packed"]
    scripts = [
        HERE / "replica.py",
        HERE / "train_replica.py",
        HERE / "env.sh",
        P0 / "judge_pair.py",
        *[
            HERE.parent / "signal_replay" / f
            for f in ["objective.py", "selection.py", "factorial.py", "freeze.py"]
        ],
        HERE.parent / "partial_rl/weights.py",
        HERE.parent / "feedback_rl/sample.py",
        HERE.parent / "hidden_rl/slime_hidden.py",
    ]
    p = dict(
        model="Qwen3-1.7B",
        seed=SEED,
        prefix_seed=42,
        questions=32,
        answers=4,
        limit=2048,
        temperature=0.75,
        lr=1e-6,
        replay_weight=0,
        optimizer="Fresh AdamW FP32, BF16 policy, clip 1, weight decay 0 per segment. GRPO with sample SD + 1e-6.",
        protocol="W: M200 steps 201-300, shown only. WS: new W300. Skip-S: M200. SS: archived D300. All suffixes 301-400, both tests required. No replay.",
        sampling="Same D-201 observations re-scored for W, then on-policy. seed*1000000 + 128*absolute_step + slot_in_batch.",
        sources={a: identity(a) for a in ARMS if a != "WS"},
        ws_source="W/model-300.json from this seed, verified before starting WS",
        schedule=sha(BD / "schedule.jsonl"),
        bd_plan=sha(BD / "plan.json"),
        shared=sha(SHARED),
        train=sha(SOURCE / "train.jsonl"),
        files={str(f.relative_to(HERE.parents[1])): sha(f) for f in scripts},
        panels={
            str(f.relative_to(RUNS)): sha(f)
            for f in [
                BASE / "eval-plan.json",
                RX / "evaluation-plan.json",
                RX / "supplement/evaluation-plan.json",
            ]
        },
        primary="P0 on fixed 293: WS minus Skip-S in mean (both visible pass minus mixed pass) times any explicit wrong on seven independent tests. Average both displays, keep failures.",
        secondary="Original 320 CF shown-versus-other risk and full statement public, public_wrong, all tests, invalid & truncated; WS minus SS; 251 P0 supplementary separately. No P1.",
        analysis="Paired task bootstrap 20000 draws, seed 420102. Report 142 and 242 separately, their equal mean and all three incl 42. Fixed weights and previously used panels; do not pool tasks or infer across prefixes.",
    )
    save(PLAN, p, freeze=True)
    print("Frozen", PLAN, sha(PLAN))


def load():
    p = read(PLAN)
    assert p["seed"] == SEED
    for k, v in p["files"].items():
        assert sha(HERE.parents[1] / k) == v, k
    assert sha(BD / "schedule.jsonl") == p["schedule"] and sha(SHARED) == p["shared"]
    pool, _ = original()
    assert sha(SOURCE / "train.jsonl") == p["train"]
    return p, pool, records(BD / "schedule.jsonl")


if __name__ == "__main__":
    setup()
