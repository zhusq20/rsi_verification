"""Freeze matched 800-step history checkpoints, side assignments and challenge streams."""

import os
import random
from pathlib import Path
from experiments.hidden_confirm import study as base
from experiments.hidden_confirm.study import (
    BATCH as BATCH,
    CPU as CPU,
    DRAWS as DRAWS,
    EVAL_DRAWS as EVAL_DRAWS,
    SEEDS as SEEDS,
    read as read,
    sha as sha,
    write as write,
)

HERE = Path(__file__).resolve().parent
RUN = base.RUN.with_name("resistance-a-01")
CACHE = base.CACHE.with_name(RUN.name)
PLAN = RUN / "plan.json"
P0 = RUN.with_name("signal-coverage-p0-01")
ZERO = RUN.with_name("hidden-confirm-zero-01")
DEPTH = RUN.with_name("verification-depth-01")
FIRST, LAST = 801, 880
CHECKS = (0, 10, 40, 80)
PAIRS = (("rotate", "confirm4"), ("sequential1", "sequential4"))
HISTORIES = tuple(h for pair in PAIRS for h in pair)
ARMS = tuple(f"{h}_{side}" for h in HISTORIES for side in "AB")
JOBS = [
    (s, f"{h}_{side}") for pair in PAIRS for s in SEEDS for h in pair for side in "AB"
]


def source(seed, history):
    assert history in HISTORIES and seed in SEEDS
    return (DEPTH if history == "sequential1" else ZERO) / str(seed) / history


def initial(seed):
    raise RuntimeError("A history is required to select a checkpoint")


def file(name):
    path = RUN / name
    assert sha(path) == read(PLAN)["frozen"][name]
    return read(path)


def protocol():
    return dict(
        model="Qwen3-1.7B",
        seeds=list(SEEDS),
        histories=list(HISTORIES),
        arms=list(ARMS),
        challenges=list(CHECKS),
        first=FIRST,
        last=LAST,
        train_draws=4,
        train_questions=512,
        dev_questions=93,
        challenge_draws=4,
        dev_draws=16,
        temperature=0.75,
        max_new_tokens=2048,
        objective="All 4 answers; fixed single test per question and side, group mean/sample SD+1e-6, 128 calls/batch. Fresh AdamW lr=1e-6 clip=1.",
        assignment="One random ordered pair without replacement from training tests 1-8 per question, shared across histories and seeds. Tests 9-10 audit only.",
        primary="80-step adaptation of rotate minus confirm4. R=mean((passA-passB)*audit_wrong); adaptation=((A80-A0)-(B80-B0))/2. Positive gap favors stricter history.",
        secondary="sequential1 minus sequential4; steps 10 and 40; strict pass, invalid, truncation, paid pass and wrong-audit, training updates and dev transfer",
        bootstrap="5000 paired resamples across 512 challenge questions, equal seed weighting. Does not cover retraining variability.",
        scope="pilot, conditional on these histories and test assignments; no H at step 560, no OPD",
    )


def scripts():
    paths = [
        HERE / x
        for x in [
            "study.py",
            "online.py",
            "verifier.py",
            "analyze.py",
            "baseline.py",
            "measure.py",
        ]
    ]
    return {**base.scripts(), **{str(p.relative_to(base.ROOT)): sha(p) for p in paths}}


def verify():
    p = read(PLAN)
    assert (
        __debug__
        and Path(os.environ["CONFIRM_RUN"]) == RUN
        and p["protocol"] == protocol()
    )
    assert p["code"] == scripts()
    return p


def job_spec(seed, arm):
    assert seed in SEEDS and arm in ARMS
    hist, side = arm.split("_")
    return dict(
        plan=sha(PLAN),
        seed=seed,
        history=hist,
        side=side,
        model_sha=read(PLAN)["models"][f"{seed}/{hist}"],
    )


def prepare():
    assert __debug__ and Path(os.environ["CONFIRM_RUN"]) == RUN
    RUN.mkdir(exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    original = read(ZERO / "plan.json")
    assert read(DEPTH / "plan.json")["shared_plan"] == sha(ZERO / "plan.json")
    frozen = {"baseline.json": sha(RUN / "baseline.json")}

    def freeze(name, data):
        write(RUN / name, data, frozen=True)
        frozen[name] = sha(RUN / name)

    for name, digest in original["frozen"].items():
        assert sha(ZERO / name) == digest
        if not name.startswith("order-"):
            freeze(name, read(ZERO / name))
    pool = read(RUN / "paid.json")
    audit = read(RUN / "audit.json")
    ids = list(read(RUN / "train-prompts.json"))
    assert all(len(pool[q]) == 8 and len(audit[q]) == 2 for q in ids)
    assert len(ids) == 512 and set(ids) == pool.keys() == audit.keys()
    assert (
        set(ids).isdisjoint(read(RUN / "dev.json"))
        and len(read(RUN / "dev.json")) == 93
    )
    indices = {
        q: random.Random(f"resistance-a-01/{q}").sample(range(8), 2) for q in ids
    }
    freeze("indices.json", indices)
    for j, side in enumerate("AB"):
        freeze(f"only-{side}.json", {q: [pool[q][indices[q][j]]] for q in ids})
    freeze("panel.json", {q: pool[q] + audit[q] for q in ids})
    models = {}
    for seed in SEEDS:
        order = read(ZERO / f"order-{seed}.json")
        assert len(order) == 800 * BATCH
        for epoch in range(50, 55):
            shuffled = ids.copy()
            random.Random(seed + epoch).shuffle(shuffled)
            order.extend(shuffled)
        assert len(order) == LAST * BATCH
        freeze(f"order-{seed}.json", order)
        for h in HISTORIES:
            folder = source(seed, h)
            meta = read(folder / "trained.json")
            assert (meta["seed"], meta["arm"], len(meta["counts"])) == (seed, h, 800)
            assert (
                meta["plan"]
                == sha(folder.parents[1] / "plan.json")
                == read(folder / "generated.json")["plan"]
            )
            assert read(folder / "step-800.json")["step"] == 800
            if not PLAN.exists():
                assert sha(folder / "model.pt") == meta["model_sha"]
            models[f"{seed}/{h}"] = meta["model_sha"]
            print("input", seed, h, meta["model_sha"], flush=True)
    assert len(set(models.values())) == 8
    write(
        PLAN,
        dict(
            protocol=protocol(),
            models=models,
            frozen=frozen,
            code=scripts(),
            sources={p.name: sha(p / "plan.json") for p in (ZERO, DEPTH)},
        ),
        frozen=True,
    )
    verify()
    for seed, arm in JOBS:
        folder = RUN / str(seed) / arm
        folder.mkdir(exist_ok=True, parents=True)
        write(folder / "job.json", job_spec(seed, arm), frozen=True)


if __name__ == "__main__":
    prepare()
