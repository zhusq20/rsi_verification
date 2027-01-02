"""Three common weak suffixes. The first 400 rows of history differ by design."""

import os
from pathlib import Path
from freeze import CACHE, OUT, PREFIX, SOURCE, SEED, RUNS, P0, original, ORIGINAL, order
from selection import read, records, save, sha, jsonl

HERE = Path(__file__).resolve().parent
BASE = RUNS / "p0-codecontests-replay-history01-s42"
OLD = RUNS / "p0-codecontests-replay-01-s42"
PLAN = OUT / "plan.json"
ARMS = ("SS", "Skip-S", "WS")
FIRST, LAST = 401, 500
CHECKS = (405, 410, 420, 450, 500)
MODELS = {
    "SS": (BASE, "SS", 400),
    "Skip-S": (BASE, "Skip-S", 400),
    "WS": (OLD, "S", 400),
    "WW": (OLD, "W", 400),
    "A300": (PREFIX, "A", 300),
    "D300": (PREFIX, "D", 300),
    "M200": (SOURCE, "matched", 200),
}
START = SOURCE / "matched/model-200.pt"


def source(arm):
    if arm in MODELS:
        return MODELS[arm]
    name, num = arm.split("@")
    assert name in ARMS and 400 + int(num) in CHECKS
    return OUT, name, 400 + int(num)


def identity(arm):
    r, k, n = source(arm)
    if arm == "M200":
        assert sha(START) == ORIGINAL["source_sha256"]
        return dict(file=str(START.relative_to(RUNS)), sha=ORIGINAL["source_sha256"])
    f = r / k / f"model-{n}.json"
    sig = sha(f)
    assert read(r / k / f"verified-{n}.json") == dict(arm=k, step=n, meta=sig)
    return dict(file=str(f.relative_to(RUNS)), sha=sig, raw=read(f)["raw"])


def setup():
    assert (
        SEED == 42
        and OUT.name == "p0-codecontests-replay-relapse01-s42"
        and Path(os.environ["OUT"]) == OUT
    )
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True, mode=0o700)
    for a in ARMS:
        (OUT / a).mkdir(exist_ok=True)
        (CACHE / a).mkdir(exist_ok=True)
    link = Path(os.environ["WORK"]) / OUT.name
    if not link.is_symlink():
        link.symlink_to(CACHE, target_is_directory=True)
    assert link.resolve() == CACHE
    pool, _ = original()
    schedule = order(list(pool), seed=420401)[:3200]
    jsonl(OUT / "schedule.jsonl", schedule)
    old = read(BASE / "plan.json")
    p = {
        k: old[k]
        for k in (
            "model",
            "seed",
            "algorithm",
            "answers",
            "limit",
            "lr",
            "optimizer",
            "questions",
            "train_sha256",
            "temperature",
            "replay_weight",
        )
    }
    p.update(
        sources={k: identity(k) for k in MODELS},
        first=FIRST,
        last=LAST,
        checks=CHECKS,
        reward="W, shown public example only. Run other example for telemetry only.",
        order_seed=420401,
        schedule_sha256=sha(OUT / "schedule.jsonl"),
        sampling="42000000 + 128 * absolute step + position, on policy, no shared responses",
        files={
            str(f.relative_to(HERE.parents[1])): sha(f)
            for f in [
                HERE / "design_rx.py",
                HERE / "train_rx.py",
                P0 / "judge_pair.py",
                *[
                    HERE.parent / "signal_replay" / s
                    for s in ("objective.py", "selection.py", "factorial.py")
                ],
            ]
        },
    )
    save(PLAN, p, freeze=True)
    print(OUT)


def load():
    p = read(PLAN)
    for path, digest in p["files"].items():
        assert sha(HERE.parents[1] / path) == digest
    pool, _ = original()
    assert sha(OUT / "schedule.jsonl") == p["schedule_sha256"]
    schedule = records(OUT / "schedule.jsonl")
    assert schedule == order(list(pool), seed=p["order_seed"])[:3200]
    return p, pool, schedule


if __name__ == "__main__":
    setup()
