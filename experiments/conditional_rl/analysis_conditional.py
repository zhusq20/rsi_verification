"""Fixed-checkpoint, paired analysis. Conditional minus unconditional historical order."""

import csv
import numpy as np
from game import OUT, ARMS, CHECKS, REF, read, save, digest, lines
from report import write
from results_game import bootstrap, collect, stats
from training_game import main as training
from second_test import main as second


def aggregate(a, t, weights):
    rows = collect(a, t)
    data = stats(rows, weights)
    if a == "H":
        with (REF / "means.csv").open() as f:
            old = next(
                r for r in csv.DictReader(f) if r["arm"] == a and r["step"] == str(t)
            )
        for k, v in data.items():
            assert np.isclose(v[0], float(old[k]), rtol=0, atol=1e-12)
    return rows, data


def contrast(label, c, h):
    out = []
    for k in c:
        v = (c[k] - h[k]) * (1 if k == "mean_length" else 100)
        low2, low, high, high2 = np.percentile(v[1:], [1.25, 2.5, 97.5, 98.75])
        out.append(
            dict(
                contrast=label,
                metric=k,
                estimate=v[0],
                lo95=low,
                hi95=high,
                lo975=low2,
                hi975=high2,
            )
        )
    return out


def main():
    assert read(OUT / "plan.json")["reference_result"] == digest(REF / "result.json")
    assert read(OUT / "archives.json") == {
        f"{a}-{t}": read(OUT / a / f"model-{t}.json")["raw"]
        for a in ARMS
        for t in CHECKS
    }
    training()
    second()
    w = bootstrap(918)
    means, intervals, questions, overlap = [], [], [], []
    by_step = {}
    for t in CHECKS:
        by_step[t] = {}
        paired = {}
        for a in ARMS:
            rows, v = aggregate(a, t, w)
            questions.extend(rows)
            paired[a] = rows
            by_step[t][a] = v
            means.append(
                dict(arm=a, step=t, n=len(rows), **{k: x[0] for k, x in v.items()})
            )
        assert [r["id"] for r in paired["C"]] == [r["id"] for r in paired["H"]]
        keys = ["both", "C_only", "H_only", "neither"]
        counts = dict.fromkeys(keys, 0)
        for c, h in zip(paired["C"], paired["H"], strict=True):
            counts[keys[2 * (1 - int(c["pass8"])) + (1 - int(h["pass8"]))]] += 1
        overlap.append(dict(step=t, **counts))
        intervals.extend(contrast(f"C-H@{t}", by_step[t]["C"], by_step[t]["H"]))
    changes = {
        a: {k: by_step[192][a][k] - by_step[96][a][k] for k in by_step[192][a]}
        for a in ARMS
    }
    intervals.extend(contrast("C-H@change", changes["C"], changes["H"]))
    write("overlap.csv", overlap)
    write("means.csv", means)
    write("contrasts.csv", intervals)
    write("questions.csv", questions)
    primary = [
        r
        for r in intervals
        if r["contrast"] == "C-H@192" and r["metric"] in ("partial_stopped", "full")
    ]
    assert len(primary) == 2
    joint = all(
        x["hi975"] < 0 if x["metric"] == "partial_stopped" else x["lo975"] > 0
        for x in primary
    )
    first = {a: lines(OUT / a / "batch-1.jsonl") for a in ARMS}
    same = sum(
        q["tokens"] == p["tokens"] for q, p in zip(first["C"], first["H"], strict=True)
    )
    files = [
        "plan.json",
        "archives.json",
        "trace.csv",
        "training.csv",
        "replay.csv",
        "second.csv",
        "second_groups.csv",
        "overlap.csv",
        "means.csv",
        "questions.csv",
        "contrasts.csv",
    ]
    save(
        OUT / "result.json",
        dict(
            joint=bool(joint),
            primary=primary,
            first_batch_matching=same,
            sha={n: digest(OUT / n) for n in files},
        ),
    )
    print(primary, "joint", joint, "matching", same)


if __name__ == "__main__":
    main()
