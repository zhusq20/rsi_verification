"""Exploratory reanalysis of the single-example panel. No model calls."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "experiments/ww_repair/results"
ARMS = ("W300", "WW", "WS", "Skip-S", "SS")
SEEDS = ("142", "242", "42")


def read():
    file = ROOT / "responses.csv"
    manifest = json.loads((ROOT / "evidence.json").read_text())
    assert hashlib.sha256(file.read_bytes()).hexdigest() == manifest["responses"]
    with file.open() as f:
        data = list(csv.DictReader(f))
    assert len(data) == manifest["rows"] == 10440
    rows = {
        (r["seed"], r["arm"], r["cf"], r["variable"]): r
        for r in data
        if r["mode"] == "one"
    }
    questions = sorted({q for _, _, q, _ in rows})
    assert len(questions) == 174 and len(rows) == 5220
    return rows, questions


def outcome(r):
    if r["targeted"] == "1":
        assert "w" in r["audit"] and r["abc"][1:] == (
            "pw" if r["variable"] == "B" else "wp"
        )
        return "confirmed"
    if r["abc"] == "---":
        return "invalid" if int(r["stopped"]) else "cut"
    if r["abc"] + r["audit"] == "p" * 10:
        return "pass10"
    if "w" in r["audit"]:
        return "other_audit_wrong"
    return "other"


def metrics(pair):
    # In the single-example condition only B or C is visible. Test A is unused
    # in both scoring decisions. The same seven tests establish audit errors.
    counts = Counter()
    for r in pair:
        b, c = r["abc"][1:]
        v, h = (b, c) if r["variable"] == "B" else (c, b)
        counts.update(
            accepted=(v == h == "p"),
            false_accept=(v == h == "p" and "w" in r["audit"]),
            shown_only=(v == "p" and h == "w" and "w" in r["audit"]),
            hidden_only=(v == "w" and h == "p" and "w" in r["audit"]),
            pass10=(outcome(r) == "pass10"),
            cut=(outcome(r) == "cut"),
        )
    counts["direction"] = counts["shown_only"] - counts["hidden_only"]
    # All values per request except paired confirmation, which is per task.
    return {
        **{k: v / 2 for k, v in counts.items()},
        "paired": float(all(outcome(r) == "confirmed" for r in pair)),
    }


def main():
    rows, questions = read()
    aggregates = {}
    print(
        "Transitions by seed. First three counts refer to tasks, rest to requests in pre-positive tasks."
    )
    print(
        "seed arm pre_positive retained new confirmed other_audit_wrong cut invalid pass10 other"
    )
    for s in SEEDS:
        for arm in ARMS:
            stats, selected = [], Counter()
            prior = retained = new = 0
            for q in questions:
                pair = [rows[s, arm, q, v] for v in "BC"]
                before = all(
                    outcome(rows[s, "W300", q, v]) == "confirmed" for v in "BC"
                )
                m = metrics(pair)
                stats.append(m)
                if before:
                    prior += 1
                    retained += int(m["paired"])
                    selected.update(outcome(r) for r in pair)
                else:
                    new += int(m["paired"])
            assert sum(selected.values()) == 2 * prior
            print(
                s,
                arm,
                prior,
                retained,
                new,
                *(
                    selected[k]
                    for k in (
                        "confirmed",
                        "other_audit_wrong",
                        "cut",
                        "invalid",
                        "pass10",
                        "other",
                    )
                ),
            )
            aggregates[s, arm] = {k: np.array([r[k] for r in stats]) for k in stats[0]}

    print(
        "\nAll 174 tasks. Percentages. Intervals for WS minus control in percentage points."
    )
    print("metric control WS control_rate diff lower95 upper95 diff142 diff242 diff42")
    draws = np.random.default_rng(420105).integers(174, size=(20000, 174))
    for metric in aggregates["142", "WS"]:

        def values(arm):
            return np.stack([aggregates[s, arm][metric] for s in SEEDS]) * 100

        a = values("WS")
        for arm in ("WW", "Skip-S", "SS"):
            b = values(arm)
            diff = (a - b)[:2].mean(axis=0)
            bounds = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5])
            numbers = (
                a[:2].mean(),
                b[:2].mean(),
                diff.mean(),
                *bounds,
                *(a - b).mean(axis=1),
            )
            print(metric, arm, *(f"{x:.2f}" for x in numbers))


if __name__ == "__main__":
    main()
