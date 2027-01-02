"""Depth sweep. Pin the step-zero experiment, including its two shared K=4 jobs."""

import os
from pathlib import Path
from experiments.hidden_confirm.from_zero import study as original
from experiments.hidden_confirm.study import (
    BATCH as BATCH,
    CPU as CPU,
    DRAWS as DRAWS,
    EVAL_DRAWS as EVAL_DRAWS,
    LAST as LAST,
    SEEDS as SEEDS,
    read as read,
    sha as sha,
    write as write,
)

HERE = Path(__file__).resolve().parent
FIRST = 1
DEPTHS = (1, 2, 4, 8)
ARMS = tuple(f"sequential{k}" for k in DEPTHS)
RUN = original.RUN.with_name("verification-depth-01")
CACHE = original.CACHE.with_name(RUN.name)
PLAN = RUN / "plan.json"
SHARED = original.RUN


def initial(seed):
    raise RuntimeError("Only the untrained release may initialize a depth run")


def file(name):
    return original.file(name)


def source(seed, k):
    return (SHARED if k == 4 else RUN) / str(seed) / f"sequential{k}"


def plan_data():
    base = read(original.PLAN)
    assert (
        base["code"] == original.scripts() and base["protocol"] == original.protocol()
    )
    assert base["weights"] == read(original.P2 / "plan.json")["weights"]
    p = base["protocol"].copy()
    for key in ("depth", "screen", "decision", "rotate", "primary_run"):
        del p[key]
    p.update(
        arms=list(ARMS),
        depths=list(DEPTHS),
        pairs="sequential, first fail and first K-pass per group, +1/-1; stop at pair, group exhaustion, or batch cap",
        primary="93-question dev pass@1 after 800 batches by depth. Paired K=8 minus K=1; show all depths and adjacent contrasts (exploratory).",
        secondary="After training: positive audit 2/2 rate, count passing all 10 (recheck first 8 plus saved audit), opportunities, coverage, queries, tokens, time and truncation",
        shared="Both sequential4 jobs from hidden-confirm-zero-01, unchanged. No extra K=4 training.",
    )
    paths = [
        HERE / x
        for x in (
            "study.py",
            "decide.py",
            "worker.py",
            "verifier.py",
            "evaluate.py",
            "env.sh",
        )
    ]
    return {
        **base,
        "protocol": p,
        "shared_plan": sha(original.PLAN),
        "depth_code": {x.name: sha(x) for x in paths},
    }


def verify():
    assert __debug__ and Path(os.environ["CONFIRM_RUN"]) == RUN
    plan = read(PLAN)
    assert plan == plan_data()
    return plan


def prepare():
    assert Path(os.environ["CONFIRM_RUN"]) == RUN
    RUN.mkdir(exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    plan = plan_data()
    for name, digest in plan["frozen"].items():
        assert sha(SHARED / name) == digest
    assert Path(os.environ["MODEL"]) == Path(plan["source"])
    write(PLAN, plan, frozen=True)
    verify()
    print(PLAN, sha(PLAN))


if __name__ == "__main__":
    prepare()
