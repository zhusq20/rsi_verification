"""Post hoc checks for the manuscript outline. Only reads archived tables."""

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
REPLAY = EXP / "signal_replay/results"
RELAPSE = EXP / "relapse/results"


def read(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def development():
    start = {
        r["id"]: int(r["confirmed"])
        for r in read(EXP / "p0_codecontests/results/paired.csv")
        if r["model"] == "start-200"
    }
    fork = {
        r["id"]: int(r["confirmed"])
        for r in read(REPLAY / "pilot-42/behavior.csv")
        if r["model"] == "A"
    }
    switches = [
        r
        for r in read(REPLAY / "scoring/42/behavior/by-question.csv")
        if r["metric"] == "confirmed" and r["group"] == "all"
    ]
    review = read(EXP / "history_repair/results/dev-review.csv")
    endpoints = {
        "W" + arm: {r["id"]: int(float(r[arm])) for r in switches} for arm in "WUMS"
    }
    for arm in ("WS", "Skip-S", "SS"):
        flags = {
            r["id"]: int(r["state"] == "confirmed") for r in review if r["arm"] == arm
        }
        # The replay experiment's S and the history comparison's WS are the same model.
        assert endpoints.setdefault(arm, flags) == flags
    assert len(start) == len(fork) == 77 and start.keys() == fork.keys()
    print("Dev 77, seed 42. Columns stratified on the W path, not each arm's past.")
    strata = [(a, b) for a in (0, 1) for b in (0, 1)]
    print("M200/A300", *(f"{a}/{b}" for a, b in strata), "total", sep="\t")
    for arm, values in [("n", dict.fromkeys(start, 1)), *endpoints.items()]:
        assert values.keys() == start.keys()
        totals = Counter()
        for q, v in values.items():
            totals[start[q], fork[q]] += v
        print(arm, *(totals[s] for s in strata), sum(values.values()), sep="\t")


def transitions(folder, size):
    path = folder / "p0_prompt.csv"
    checks = json.loads((RELAPSE / "checks.json").read_text())
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == checks[str(path.relative_to(ROOT))]
    )
    rows = read(path)
    arms = ("A300", "WW", "WS")
    data = {}
    for r in rows:
        if r["arm"] not in arms:
            continue
        key = (r["arm"], r["id"], r["display"])
        assert key not in data
        data[key] = r
    ids = sorted({q for _, q, _ in data})
    assert len(ids) == size and len(data) == len(arms) * 2 * size
    metrics = (
        "both_error",
        "cross_error",
        "premium",
        "explicit",
        "evidence",
        "alltests",
        "invalid",
    )
    groups = ("one", "both", "other", "all")
    counts = np.zeros((size, len(groups), 1 + len(arms) * len(metrics)), dtype=int)
    for i, q in enumerate(ids):
        for display in ("0", "1"):
            initial, ww, ws = (data[arm, q, display] for arm in arms)
            assert initial["cf_id"] == ww["cf_id"] == ws["cf_id"]
            # Exactly one displayed example passed AND at least one independent wrong output.
            hits = int(initial["first_error"]) + int(initial["second_error"])
            index = {1: 0, 2: 1, 0: 2}[hits]
            values = [1]
            for r in (initial, ww, ws):
                assert int(r["premium"]) == int(r["both_error"]) - int(r["cross_error"])
                assert int(r["evidence"]) <= int(r["explicit"]) <= int(r["both_error"])
                values.extend(int(r[m]) for m in metrics)
            counts[i, index] += values
            counts[i, -1] += values
    assert np.array_equal(counts[:, :-1].sum(axis=1), counts[:, -1])
    print(f"\nDouble display, seed 42, {size} tasks. Counts by A300 outcome.")
    print("A300 stratum", "tasks", "requests", "arm", *metrics, sep="\t")
    for j, label in enumerate(groups):
        n, *other = counts[:, j].sum(axis=0)
        tasks = np.count_nonzero(counts[:, j, 0])
        for arm, values in zip(arms, np.reshape(other, (3, -1))):
            print(label, tasks, n, arm, *values, sep="\t")
    # Resample tasks, keeping all their prompts and both endpoints paired.
    # The conditional estimate weights each qualifying request equally.
    den = counts[:, 0, 0]
    delta = counts[:, 0, 1 + 2 * len(metrics)] - counts[:, 0, 1 + len(metrics)]
    rng = np.random.default_rng(420103)
    ix = rng.integers(size, size=(20000, size))
    dist = 100 * delta[ix].sum(axis=1) / den[ix].sum(axis=1)
    lo, hi = np.percentile(dist, [2.5, 97.5])
    print(
        f"one: WS - WW, both_error, pp = {100 * delta.sum() / den.sum():.2f} [{lo:.2f}, {hi:.2f}]"
    )


def training():
    steps = {
        42: read(EXP / "history_repair/results/steps.csv"),
        **{
            s: read(EXP / f"repair_replication/results/steps-{s}.csv")
            for s in (142, 242)
        },
    }
    credit = read(Path(__file__).with_name("repair_credit.csv"))
    print("\nTwo-test training visits. Stalled is a subset of all_zero.")
    fields = ("stalled", "all_zero", "active", "all_both", "recoverable")
    print("seeds", "arm", "window", "n", *fields, sep="\t")
    for seeds in ((42,), (142,), (242,), (142, 242)):
        label = "+".join(map(str, seeds))
        for arm in ("WS", "Skip-S", "SS"):
            runs = [[r for r in steps[s] if r["arm"] == arm] for s in seeds]
            for run in runs:
                assert sorted(int(r["step"]) for r in run) == list(range(301, 401))
                for r in run:
                    assert (
                        sum(int(r[f]) for f in ("active", "all_zero", "all_both")) == 32
                    )
                    assert sum(
                        int(r[f]) for f in ("stalled", "recoverable", "all_both")
                    ) == int(r["all_shown"])
            (ref,) = [r for r in credit if r["seed"] == label and r["arm"] == arm]
            for begin in (301, 326, 351, 376, None):
                subset = [
                    r
                    for run in runs
                    for r in run
                    if begin is None or begin <= int(r["step"]) < begin + 25
                ]
                n = 32 * len(subset)
                totals = {k: sum(int(r[k]) for r in subset) for k in fields}
                if begin is None:
                    assert n == int(ref["groups"])
                    assert all(totals[k] == int(ref[k]) for k in ("stalled", "active"))
                window = f"{begin}-{begin + 24}" if begin else "all"
                print(label, arm, window, n, *totals.values(), sep="\t")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run with Python assertions enabled.")
    development()
    transitions(RELAPSE, 293)
    transitions(RELAPSE / "supplement", 251)
    training()
