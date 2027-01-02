"""Paired late contrasts on the panels and a separate, question-clustered early contrast."""

import argparse
from collections import defaultdict
from statistics import mean
from pathlib import Path
from diagnostics import CONTRASTS, table, write_csv
from extended_report import effect, question_order
from panel_roster import DEST, PANELS, SIZES
from selection import read, sha, save

METRICS = ("strict", "previous", "passed", "both", "relaxed")
PAIRS = (
    *CONTRASTS,
    ("S", "W"),
    ("U", "W"),
    ("M", "W"),
    ("S", "M"),
    ("S", "U"),
    ("D", "B"),
)


def load_panel(root):
    verified = read(root / "verified.json")
    assert verified["plan"] == sha(root / "audit-plan.json")
    assert all(sha(root / f) == h for f, h in verified["outputs"].items())
    assert read(root / "frame.json")["roster"] == sha(root / "selected.csv")
    check = {r["program"]: r for r in table(root / "grades.csv")}
    answers = []
    for r in table(root / "selected.csv"):
        k = r["program"]
        if k:
            assert check[k]["id"] == r["id"]
        answers.append(
            dict(
                **r,
                **{
                    m: int(check[k][m]) if k else 0
                    for m in (
                        "tests",
                        "changed",
                        "passed",
                        "both",
                        "relaxed",
                        "wrong",
                        "timeout",
                        "runtime",
                    )
                },
            )
        )
    return answers


def counts(panel, answers, models, pairs):
    groups = defaultdict(list)
    for r in answers:
        groups[r["model"]].append(r)
    summaries = []
    comparisons = []
    for m in models:
        values = groups[m]
        assert len(values) == len({(r["id"], r["seed"]) for r in values})
        summaries.append(
            dict(
                panel=panel,
                model=m,
                n=len(values),
                seeds=len({r["seed"] for r in values}),
                covered=sum(bool(r["tests"]) for r in values),
                **{
                    f: sum(int(r[f]) for r in values)
                    for f in (*METRICS, "changed", "wrong", "timeout", "runtime")
                },
            )
        )
    for left, right in pairs:
        stage = "early" if left == "D" else "pilot"
        for metric in METRICS:
            a, b = (
                {(r["id"], r["seed"]): int(r[metric]) for r in groups[m]}
                for m in (left, right)
            )
            assert set(a) == set(b) and len(a) % SIZES[panel] == 0
            paired = defaultdict(list)
            for k in a:
                paired[k[0]].append(a[k] - b[k])
            order = question_order(paired, stage, panel)
            assert len(order) == SIZES[panel]
            comparisons.append(
                dict(
                    panel=panel,
                    stage=stage,
                    metric=metric,
                    left=left,
                    right=right,
                    n=len(a),
                    left_pass=sum(a.values()),
                    right_pass=sum(b.values()),
                    left_only=sum(a[k] > b[k] for k in a),
                    right_only=sum(a[k] < b[k] for k in a),
                    **effect([mean(paired[k]) for k in order]),
                )
            )
    return summaries, comparisons


def report(panel):
    root = DEST / panel
    answers = load_panel(root)
    summaries, comparisons = counts(panel, answers, "ASRTWUMBD", PAIRS)
    by_task = defaultdict(list)
    for r in table(root / "grades.csv"):
        by_task[r["id"]].append(r)
    failures = []
    for k, g in sorted(by_task.items()):
        failures.append(
            dict(
                id=k,
                programs=len(g),
                tests=g[0]["tests"],
                **{
                    f: sum(int(r[f]) for r in g)
                    for f in (
                        "passed",
                        "both",
                        "relaxed",
                        "wrong",
                        "timeout",
                        "runtime",
                        "changed",
                    )
                },
            )
        )
    outputs = {}
    for name, values in (
        ("answers", answers),
        ("summary", summaries),
        ("contrasts", comparisons),
        ("tasks", failures),
    ):
        path = root / (name + ".csv")
        write_csv(path, values, freeze=True)
        outputs[path.name] = sha(path)
    save(
        root / "report.json",
        dict(
            outputs=outputs,
            checked=sha(root / "verified.json"),
            script=sha(Path(__file__)),
        ),
        freeze=True,
    )
    for r in summaries:
        print(r["model"], *[r[m] for m in METRICS], "coverage", r["covered"])
    for r in comparisons:
        if r["metric"] == "passed" and r["left"] + r["right"] in ("TR", "SW", "DB"):
            print(r)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=PANELS)
    report(p.parse_args().panel)
