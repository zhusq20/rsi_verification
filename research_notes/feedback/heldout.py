"""Audit the 93 unseen questions using the saved feedback-01 test outcomes."""

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "runs/full_rl"
STUDY = RUNS / "feedback-01"
METRICS = (
    "strict",
    "single_false",
    "single_given_fail",
    "R",
    "M",
    "single",
    "single_given_runnable_fail",
)
ARMS = ("base", "p2/trunk", "p2/stay", "p2/switch")


def question_scores(seed, arm, ids):
    root = STUDY / str(seed)
    alloc = json.loads((root / "assignment.json").read_text())
    assert not set(ids).intersection(alloc["switch"])
    folder = root / arm / "evaluation"
    rows = [
        json.loads(line)
        for offset in range(0, len(ids), 32)
        for line in (folder / f"eval-{offset}.jsonl").read_text().splitlines()
    ]
    assert len(rows) == len(ids) * 16
    scores = []
    for i, row in enumerate(rows):
        q = ids[i // 16]
        assert (row["id"], row["slot"], row["seed"]) == (
            q,
            i % 16,
            seed * 1000000 + 500000 + i,
        )
        mask = row["mask"]
        assert len(mask) == 10 and set(mask) <= set("01IET")
        paid = alloc["paid"][q]
        s, h = mask[paid] == "1", mask[1 - paid] == "1"
        fail = mask[-2:] != "11"
        strict = mask == "1" * 10
        # Average over all ten possible choices of one test, without resampling.
        single = mask.count("1") / 10
        runnable_fail = not strict and set(mask) <= set("01")
        scores.append(
            (
                strict,
                single - strict,
                (s - h) * fail,
                s * fail,
                single,
                runnable_fail,
                single * runnable_fail,
            )
        )
    return np.array(scores).reshape(len(ids), 16, -1).mean(axis=1)


def summarize(means):
    strict, false, r, m, single, runnable, passed = means.T
    return np.stack(
        (strict, false, false / (1 - strict), r, m, single, passed / runnable), axis=-1
    )


def main():
    source = RUNS / "hidden-long-02"
    ids = [
        json.loads(line)["id"]
        for line in (source / "eval.jsonl").read_text().splitlines()
    ]
    train = {
        json.loads(line)["id"]
        for line in (source / "train.jsonl").read_text().splitlines()
    }
    assert (
        len(ids) == len(set(ids)) == 93 and len(train) == 512 and train.isdisjoint(ids)
    )
    # Resample whole questions jointly across arms. Keep training seeds separate.
    draws = np.random.default_rng(121225).integers(93, size=(5000, 93))
    results = []
    for seed in (42, 137):
        points, samples = {}, {}
        for arm in ARMS:
            scores = question_scores(seed, arm, ids)
            points[arm] = summarize(scores.mean(axis=0))
            samples[arm] = summarize(scores[draws].mean(axis=1))
            print(seed, arm, np.round(100 * points[arm], 2))
        for a, b in [
            *((arm, None) for arm in ARMS),
            (ARMS[1], ARMS[0]),
            (ARMS[2], ARMS[0]),
            (ARMS[3], ARMS[0]),
            (ARMS[3], ARMS[2]),
        ]:
            point = points[a] - points.get(b, 0)
            lo, hi = np.quantile(samples[a] - samples.get(b, 0), [0.025, 0.975], axis=0)
            for k, name in enumerate(METRICS):
                results.append((seed, a, b or "", name, point[k], lo[k], hi[k]))
    with (HERE / "heldout.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("seed", "arm", "minus", "metric", "estimate", "lo", "hi"))
        writer.writerows(results)


if __name__ == "__main__":
    main()
