"""Late no-replay controls. The pre-existing strict cell is always read-only."""

from collections import Counter
import argparse
import itertools
import math

from freeze import HERE, OUT, PLAN, SEED
from selection import (
    FIRST,
    LAST,
    BOTH,
    DRAWS,
    groups,
    read,
    records,
    sha,
    save,
    strict_score,
)

NEW = ("W", "U", "M")
CELLS = {"W": (False, False), "U": (True, False), "M": (False, True), "S": (True, True)}
DESIGN = HERE / "protocol/FACTORIAL_zh.md"
MANIFEST = HERE / "protocol/factorial-42.json"
DEST = HERE / "results/factorial-42"


def assign(rows, arm):
    """Turn strict scoring on independently in full-credit ties and elsewhere."""
    full_rule, other_rule = CELLS[arm]
    counts = Counter()
    for _, g in groups(rows):
        shown = [int(r["tests"][0] == "pass") for r in g]
        joint = [int(r["tests"] == BOTH) for r in g]
        full = all(shown)
        use_joint = full_rule if full else other_rule
        reward = joint if use_joint else shown
        m = sum(reward)
        n = len(reward)
        assert n == DRAWS
        sd = (m * (n - m) / (n * (n - 1))) ** 0.5
        counts.update(
            shown=sum(shown),
            both=sum(joint),
            active=int(0 < m < n),
            all_shown=int(full),
            all_zero=int(not any(joint)),
            recoverable=int(full and 0 < sum(joint) < n),
            stalled=int(full and not any(joint)),
            all_both=int(all(joint)),
        )
        for r, v in zip(g, reward, strict=True):
            r.update(
                reward=v,
                valid="invalid" not in r["tests"],
                size=n,
                adv=(v - m / n) / (sd + 1e-6),
            )
    return dict(counts)


def observations(rows):
    return [{k: v for k, v in r.items() if k not in {"reward", "adv"}} for r in rows]


def declared():
    assert SEED == 42 and sha(PLAN) == sha(OUT / "plan.json")
    assert sha(OUT / "shared-301.jsonl") == read(PLAN)["shared_301_sha256"]
    return dict(
        seed=SEED,
        pilot=sha(PLAN),
        protocol=sha(DESIGN),
        cells={k: list(v) for k, v in CELLS.items()},
        first_step=FIRST,
        last_step=LAST,
        source=read(PLAN)["source_raw_sha256"],
        shared=sha(OUT / "shared-301.jsonl"),
        strict_cell=sha(OUT / "S/model-400.json"),
        scripts={
            k: sha(HERE / k)
            for k in (
                "factorial.py",
                "train_replay.py",
                "objective.py",
                "selection.py",
                "freeze.py",
            )
        },
    )


def verify():
    config = declared()
    assert config == read(MANIFEST) == read(OUT / "factorial-42.json")
    return config


def exhaustive():
    count = 0
    for seq in itertools.product(range(4), repeat=4):
        rows = [
            dict(
                id="q",
                show=0,
                slot=i,
                tests=["pass" if s & b else "wrong" for b in (1, 2)],
            )
            for i, s in enumerate(seq)
        ]
        active = {}
        for arm, (u, m) in CELLS.items():
            sample = [r.copy() for r in rows]
            info = assign(sample, arm)
            use_joint = u if all(s & 1 for s in seq) else m
            expected = [int(s == 3 if use_joint else s & 1) for s in seq]
            mu = sum(expected) / 4
            sd = math.sqrt(sum((z - mu) ** 2 for z in expected) / 3)
            assert [r["reward"] for r in sample] == expected
            for r, z in zip(sample, expected, strict=True):
                assert math.isclose(r["adv"], (z - mu) / (sd + 1e-6), abs_tol=1e-12)
            active[arm] = [r["adv"] for r in sample]
            assert info["active"] == int(len(set(expected)) > 1)
            if arm == "S":
                ref = [r.copy() for r in rows]
                assert info == strict_score(ref) and sample == ref
        for i in range(4):
            assert (
                abs(active["S"][i] - active["U"][i] - active["M"][i] + active["W"][i])
                < 1e-10
            )
        count += 1
    return count


def strict_run():
    n = 0
    for step in range(FIRST, LAST + 1):
        path = OUT / f"S/batch-{step}.jsonl"
        meta = read(OUT / f"S/step-{step}.json")
        assert sha(path) == meta["batch_sha"]
        rows = records(path)
        original = [r.copy() for r in rows]
        assert assign(rows, "S") == meta["groups"]
        assert rows == original
        n += len(rows)
    return n


def prepare():
    cases = exhaustive()
    reference = strict_run()
    assert cases == 256 and reference == 12800
    print("Checked", cases, "patterns and", reference, "strict-only responses")
    config = declared()
    save(MANIFEST, config, freeze=True)
    save(OUT / "factorial-42.json", config, freeze=True)
    assert verify() == config
    for arm in NEW:
        (OUT / arm).mkdir(exist_ok=True)
    print("control plan", sha(MANIFEST))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "verify"])
    a = p.parse_args()
    if a.action == "prepare":
        prepare()
    else:
        verify()
        print("patterns", exhaustive(), "existing strict responses", strict_run())
