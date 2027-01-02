"""Step-zero protocol. Reuse only the input files, question order and rules of the paired study."""

import os
from pathlib import Path
from experiments.hidden_confirm import study as paired
from experiments.hidden_confirm.study import (
    ARMS as ARMS,
    BATCH as BATCH,
    CPU as CPU,
    DRAWS as DRAWS,
    EVAL_DRAWS as EVAL_DRAWS,
    LAST as LAST,
    P2 as P2,
    SEEDS as SEEDS,
    read as read,
    sha as sha,
    write as write,
)

HERE = Path(__file__).resolve().parent
RUN = paired.RUN.with_name("hidden-confirm-zero-01")
PLAN = RUN / "plan.json"
CACHE = paired.CACHE.with_name(RUN.name)
FIRST = 1


def initial(seed):
    raise RuntimeError("Step-zero runs must use the model release directly")


def file(name):
    path = RUN / name
    assert sha(path) == read(PLAN)["frozen"][name]
    return read(path)


def protocol():
    return dict(
        paired.protocol(),
        first=FIRST,
        last=LAST,
        initialization="Original Qwen3-1.7B release, no RL prefix",
        primary_run=True,
        train_answers=(LAST - FIRST + 1) * BATCH * DRAWS,
    )


def scripts():
    paths = [HERE / n for n in ("worker.py", "study.py", "verifier.py")] + [
        HERE.parent / "analyze.py"
    ]
    return {
        **paired.scripts(),
        **{str(p.relative_to(paired.ROOT)): sha(p) for p in paths},
    }


def verify():
    plan = read(PLAN)
    assert Path(os.environ["CONFIRM_RUN"]) == RUN and plan["protocol"] == protocol()
    assert (
        plan["code"] == scripts()
        and plan["weights"] == read(P2 / "plan.json")["weights"]
    )
    assert "trunks" not in plan
    return plan


def prepare():
    assert __debug__ and Path(os.environ["CONFIRM_RUN"]) == RUN
    previous = paired.verify()
    model = Path(os.environ["MODEL"])
    RUN.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    for name, digest in previous["weights"].items():
        assert sha(model / name) == digest
    metadata = {
        p.name: sha(p) for p in model.iterdir() if p.suffix in (".json", ".txt")
    }
    for name, digest in previous["frozen"].items():
        write(RUN / name, paired.file(name), frozen=True)
        assert sha(RUN / name) == digest
    for seed in SEEDS:
        ids = read(RUN / f"order-{seed}.json")
        assert len(ids) == BATCH * LAST and len(set(ids[:BATCH])) == BATCH
    write(
        PLAN,
        dict(
            protocol=protocol(),
            source=str(model),
            weights=previous["weights"],
            metadata=metadata,
            data=previous["data"],
            frozen=previous["frozen"],
            code=scripts(),
        ),
        frozen=True,
    )
    verify()
    print(PLAN, sha(PLAN))


if __name__ == "__main__":
    prepare()
