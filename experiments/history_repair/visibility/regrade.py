"""Exploratory matched analysis of existing test outcomes. No training or new execution."""

import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[2] / "runs/full_rl/p0-codecontests-replay-history01-s42"
MODELS = ["SS", "Skip-S", "WS"]
FOLDS = list(combinations(range(10), 2))
VARS = [
    "public2_err10",
    "all12",
    "invalid",
    "both_public_pass",
    "public2_err8",
    "private2_err8",
    "one_each_err8",
    "all_public_and10",
]
PAIRS = [("WS", "Skip-S"), ("WS", "SS"), ("Skip-S", "SS")]


def load(path, digest):
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == digest
    return list(map(json.loads, data.splitlines()))


def table(name, data):
    with (HERE / name).open("w") as file:
        w = csv.DictWriter(file, list(data[0]))
        w.writeheader()
        w.writerows(data)


def sample(q, r, j):
    # For prompts with only one example, the first two results are the pair
    # in shown-first order. With all examples, identify the *same* two tests.
    t = r["tests"]
    n = len(q["public"]) if j == "full" else 1
    assert n == r["public_count"] and len(t) in (0, 10 + max(2, n))
    assert r["id"] == q["id"] + "-" + j
    if not t:
        return np.array([0, 0, 1, 0, 0, 0, 0, 0], float)
    ab = [t[q["public"].index(case)] for case in q["pair"]] if j == "full" else t[:2]
    h = t[-10:]
    success = ab == ["pass", "pass"]
    error = "wrong" in h
    out = np.array(
        [
            success and error,
            success and set(h) == {"pass"},
            False,
            success,
            0,
            0,
            0,
            set(t) == {"pass"},
        ],
        float,
    )
    # Average over all ways to partition 10 private tests into two checks
    # and eight disjoint audit cases. Same eight for every verifier per fold.
    for a, b in FOLDS:
        if any(x == "wrong" for i, x in enumerate(h) if i != a and i != b):
            out[4] += success
            out[5] += h[a] == h[b] == "pass"
            # For full prompts, average over both public choices. Otherwise take the shown one.
            shown = ab.count("pass") / 2 if j == "full" else int(ab[0] == "pass")
            out[6] += shown * ((h[a] == "pass") + (h[b] == "pass")) / 2
    out[4:7] /= len(FOLDS)
    assert out[5] == (h.count("pass") * (h.count("pass") - 1) / 90 if error else 0)
    return out


def main():
    receipt = json.loads((HERE.parent / "results/manifest.json").read_bytes())
    qs = [
        q
        for q in load(RUN / "panel.jsonl", receipt["plan"]["files"]["panel.jsonl"])
        if q["panel"] == "cf"
    ]
    assert len(qs) == 320 and sum(len(q["public"]) == 2 for q in qs) == 154
    raw = {}
    per_question = []
    for model in MODELS:
        rows = load(
            RUN / "evaluation" / model / "results.jsonl",
            receipt["predictions"][model]["digest"],
        )
        data = {r["id"]: r for r in rows}
        assert len(data) == len(rows) == 1460
        raw[model] = []
        for q in qs:
            assert len(q["pair"]) == 2 and all(
                q["public"].count(c) == 1 for c in q["pair"]
            )
            if len(q["public"]) == 2:
                assert q["public"] == q["pair"]
            values = [sample(q, data[q["id"] + "-" + j], j) for j in ("0", "1", "full")]
            arr = np.stack([(values[0] + values[1]) / 2, values[2]])
            raw[model].append(arr)
            for j, mode in enumerate(["one", "all"]):
                per_question.append(
                    dict(
                        id=q["cf_id"],
                        public_examples=len(q["public"]),
                        model=model,
                        shown=mode,
                        **dict(zip(VARS, arr[j])),
                    )
                )
        raw[model] = np.stack(raw[model])
    table("per_question.csv", per_question)
    totals = []
    estimates = []
    for group, mask in [
        ("exactly2", [len(q["public"]) == 2 for q in qs]),
        ("more_than2", [len(q["public"]) > 2 for q in qs]),
        ("all", [True] * len(qs)),
        (
            "exactly2_clean",
            [
                len(q["public"]) == 2
                and q["cf_id"]
                not in {"868/C", "868/B", "982/A", "886/A", "1131/D", "125/B", "382/D"}
                for q in qs
            ],
        ),
        (
            "exactly2_valid",
            [
                len(q["public"]) == 2 and all(not raw[m][i, :, 2].any() for m in MODELS)
                for i, q in enumerate(qs)
            ],
        ),
    ]:
        n = sum(mask)
        rng = np.random.default_rng(20270103)
        w = rng.multinomial(n, [1 / n] * n, 20000).astype(float) / n
        for m in MODELS:
            for j, mode in enumerate(["one", "all"]):
                values = raw[m][mask, j, :]
                totals.append(
                    dict(
                        group=group,
                        model=m,
                        shown=mode,
                        n_tasks=n,
                        **{k: round(100 * v, 6) for k, v in zip(VARS, values.mean(0))},
                    )
                )
        for x, y in PAIRS:
            d = (raw[x] - raw[y])[mask]
            for mode, mat in [
                ("one", d[:, 0]),
                ("all", d[:, 1]),
                ("all_minus_one", d[:, 1] - d[:, 0]),
            ]:
                mat = np.column_stack(
                    (mat, mat[:, 4] - mat[:, 5], mat[:, 4] - mat[:, 6])
                )
                intervals = np.quantile((w @ mat) * 100, [0.025, 0.975], axis=0)
                for j, metric in enumerate(
                    VARS
                    + ["public2_minus_private2_err8", "public2_minus_one_each_err8"]
                ):
                    estimates.append(
                        dict(
                            group=group,
                            n_tasks=n,
                            a=x,
                            b=y,
                            shown=mode,
                            metric=metric,
                            delta_pp=round(mat[:, j].mean() * 100, 6),
                            ci_low=round(intervals[0, j], 6),
                            ci_high=round(intervals[1, j], 6),
                        )
                    )
    table("rates.csv", totals)
    table("contrasts.csv", estimates)


if __name__ == "__main__":
    main()
