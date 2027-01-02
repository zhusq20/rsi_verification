"""WW-only configuration for the immutable repair_replication/train_replica.py driver."""

import os
from pathlib import Path

from factorial import assign
from freeze import CACHE, OUT, RUNS, SEED, SOURCE, batch, original, order, verify
from selection import jsonl, read, records, save, sha, validate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREV = RUNS / f"p0-codecontests-replay-repair02-s{SEED}"
SCHEDULE = RUNS / f"p0-codecontests-bd01-s{SEED}/schedule.jsonl"
PLAN = OUT / "plan.json"
ARMS = ("WW",)
SHARED = PREV / "WS/batch-301.jsonl"
START = None  # No initial M200 loading in this run.


def source(arm):
    assert arm == "WW"
    return PREV, "W", 300


def identity(arm):
    root, name, step = source(arm)
    meta = root / name / f"model-{step}.json"
    assert read(meta.with_name("verified-300.json")) == dict(
        arm=name, step=step, meta=sha(meta)
    )
    ident = dict(file=str(meta.relative_to(RUNS)), sha=sha(meta), raw=read(meta)["raw"])
    start = read(PREV / "WS/start-301.json")
    assert start["source"] == ident and start["optimizer_states"] == 0
    assert (
        start["plan_sha"]
        == sha(PREV / "plan.json")
        == read(PREV / "W/complete.json")["plan_sha"]
    )
    return ident


def prepare():
    assert SEED in (142, 242) and OUT.name == f"p0-codecontests-replay-ww01-s{SEED}"
    assert Path(os.environ["OUT"]) == OUT
    (OUT / "WW").mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True, mode=0o700)
    link = Path(os.environ["WORK"]) / OUT.name
    if not link.is_symlink():
        link.symlink_to(CACHE, target_is_directory=True)
    assert link.resolve() == CACHE
    p = read(PREV / "plan.json")
    assert (
        sha(PREV / "plan.json")
        == read(HERE.parent / f"repair_replication/results/training-{SEED}.json")[
            "plan"
        ]
    )
    assert p["seed"] == SEED and p["schedule"] == sha(SCHEDULE)
    assert p["train"] == sha(SOURCE / "train.jsonl")
    for file, digest in p["files"].items():
        assert sha(ROOT / file) == digest, file
    pool, sched = original()
    sched[6400:] = order(list(pool), seed=SEED)[6400:]
    assert records(SCHEDULE) == sched
    verify(sched, list(pool))
    assert sha(SHARED) == read(PREV / "WS/step-301.json")["batch_sha"]
    rows = records(SHARED)
    validate(rows, batch(sched, 301), SEED, 301)
    check = [r.copy() for r in rows]
    assign(check, "S")
    assert rows == check
    assign(rows, "W")
    jsonl(OUT / "WW/batch-301.jsonl", rows)
    plan = {
        k: p[k]
        for k in (
            "model",
            "seed",
            "prefix_seed",
            "questions",
            "answers",
            "limit",
            "temperature",
            "lr",
            "replay_weight",
            "optimizer",
            "schedule",
            "train",
        )
    }
    plan.update(
        first=301,
        last=400,
        sources={"WW": identity("WW")},
        reference=sha(PREV / "plan.json"),
        shared_301=sha(SHARED),
        protocol="Same W300, optimizer reset, questions, displays and sampling indices as WS. Re-score its first 128 pre-update programs on shown example only, then independently sample steps 302-400. No replay. Second test recorded only.",
        sampling="seed*1000000 + 128*absolute_step + response index",
        files={
            **p["files"],
            **{
                str(f.relative_to(ROOT)): sha(f)
                for f in (HERE / "replica.py", HERE / "train_ww.py", HERE / "env.sh")
            },
        },
    )
    save(PLAN, plan, freeze=True)
    print("Frozen", SEED, sha(PLAN), plan["sources"]["WW"]["raw"])


def load():
    p = read(PLAN)
    assert p["seed"] == SEED and p["schedule"] == sha(SCHEDULE)
    assert p["reference"] == sha(PREV / "plan.json") and p["shared_301"] == sha(SHARED)
    for file, digest in p["files"].items():
        assert sha(ROOT / file) == digest, file
    pool, _ = original()
    return p, pool, records(SCHEDULE)


if __name__ == "__main__":
    prepare()
