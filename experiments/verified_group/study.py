"""Pin the original release, frozen task files, reference endpoints and sampling streams."""

import os
from pathlib import Path
from experiments.hidden_confirm.from_zero import study as parent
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
from experiments.hidden_confirm.from_zero.study import initial as initial

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIRST = 1
ARMS = ("group8", "pair8")
REFERENCES = ("rotate", "confirm4", "sequential2")
RUN = parent.RUN.with_name("verified-group-01")
PLAN = RUN / "plan.json"
CACHE = parent.CACHE.with_name(RUN.name)
DEPTH = RUN.with_name("verification-depth-01")


def file(name):
    return parent.file(name)


def ref(seed, arm):
    assert arm in REFERENCES
    return (DEPTH if arm == "sequential2" else parent.RUN) / str(seed) / arm


def plan_data():
    old = read(parent.PLAN)
    assert old["protocol"] == parent.protocol() and old["code"] == parent.scripts()
    assert old["weights"] == read(parent.P2 / "plan.json")["weights"]
    assert read(DEPTH / "plan.json")["shared_plan"] == sha(parent.PLAN)
    settings = old["protocol"].copy()
    settings.update(
        arms=list(ARMS),
        depth=8,
        screen=2,
        first_batch="On-policy release draws from seed-matched rotate step 1, rejudged with new selector. Steps 2-800 independently online.",
        pairs="Group8 centers all resolved labels times 2. Pair8 uses first certified positive and negative in permuted order. Unresolved 0. Identical queries on identical inputs.",
        primary="Group8 minus rotate on 93-task 10/10 Pass@1 at batch 800. Also show Pair8 minus rotate, Group8 minus Pair8 and comparisons to confirm4 and sequential2.",
        decision="Development only. Both seed differences against rotate positive, fewer wrong positives per draw and check truncation, coverage and update counts before fresh confirmation.",
    )
    refs = {}
    initial_batches = {}
    for seed in SEEDS:
        for arm in REFERENCES:
            path = ref(seed, arm) / "result.json"
            record = read(path)
            assert record["seed"] == seed and record["arm"] == arm
            assert record["plan"] == sha(path.parents[2] / "plan.json")
            assert (
                record["train"]["generated"] == 102400
                and record["dev"]["generated"] == 1488
            )
            refs[f"{seed}/{arm}"] = sha(path)
        base = ref(seed, "rotate")
        release = read(base / "release.json")
        assert release["weights"] == old["weights"] and release["plan"] == sha(
            parent.PLAN
        )
        assert release["step"] == 0 and release["verified_tensors"] == 310
        initial_batches[str(seed)] = read(base / "step-1.json")["batch_sha"]
    paths = [
        HERE / name
        for name in (
            "study.py",
            "online.py",
            "decide.py",
            "verifier.py",
            "prefix.py",
            "worker.py",
            "analyze.py",
            "env.sh",
        )
    ]
    paths += [
        ROOT / "research_notes" / name / "policy.py"
        for name in ("verified_group", "signal_coverage")
    ]
    return dict(
        old,
        protocol=settings,
        parent_sha=sha(parent.PLAN),
        reference_sha=refs,
        first_batches=initial_batches,
        code={**old["code"], **{str(p.relative_to(ROOT)): sha(p) for p in paths}},
    )


def verify():
    assert __debug__ and Path(os.environ["CONFIRM_RUN"]) == RUN
    p = read(PLAN)
    assert p == plan_data() and str(Path(os.environ["MODEL"])) == p["source"]
    return p


def prepare():
    assert __debug__ and Path(os.environ["CONFIRM_RUN"]) == RUN
    plan = plan_data()
    for name, digest in {**plan["weights"], **plan["metadata"]}.items():
        assert sha(Path(os.environ["MODEL"]) / name) == digest
    for name in plan["frozen"]:
        file(name)
    assert not set(file("eval-prompts.json")).intersection(file("train-prompts.json"))
    for seed in SEEDS:
        assert (
            sha(ref(seed, "rotate") / "batch-1.json")
            == plan["first_batches"][str(seed)]
        )
        order = file(f"order-{seed}.json")
        assert len(order) == LAST * BATCH and all(
            len(set(order[i : i + 512])) == 512 for i in range(0, len(order), 512)
        )
    RUN.mkdir(exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    write(PLAN, plan, frozen=True)
    verify()
    print("verified", PLAN, sha(PLAN))


if __name__ == "__main__":
    prepare()
