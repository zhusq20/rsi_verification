"""Verify the frozen inputs, schedule, and independence from the original seed."""

from collections import Counter
from checks import test
from design import OUT, SEED, STEPS, digest, load, read, sample_start, schedule
from evaluate import tasks


def check():
    plan = read(OUT / "plan.json")
    assert SEED == plan["seed"] and SEED != 42
    assert "".join(plan["arms"]) == "ACEF"
    assert digest(OUT / "eligibility.json") == plan["eligibility"]
    strata = read(OUT / "eligibility.json")
    assert Counter(x["split"] for x in strata.values() if x["eligible"]) == {
        "train": 80,
        "test": 20,
    }
    train = load("train")
    batches = schedule(train)
    assert len(batches) == STEPS and batches == schedule(train)
    assert Counter(q["id"] for b in batches for q in b) == {q["id"]: 12 for q in train}
    assert all(len(q["tests"]) == 4 for q in train)
    assert len(list(tasks())) == 119
    seeds = {sample_start(j) + i for j in range(1, STEPS + 1) for i in range(48)}
    assert len(seeds) == 18384 and min(seeds) > 81_030_463
    assert sample_start(1) == SEED * 1_000_000 + 128
    test()
    print(
        f"seed {SEED}: {len(batches)} steps, {min(seeds)}..{max(seeds)}, batch 1",
        [q["id"] for q in batches[0]],
    )


if __name__ == "__main__":
    check()
