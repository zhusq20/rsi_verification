"""Compute the locked paired comparisons from responses.csv with Python and NumPy."""

import argparse
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent / "results"
SEEDS = ("142", "242", "42")
ARMS = ("W300", "WW", "WS", "Skip-S", "SS")
MODES = ("one", "two")
SUBSET = "W300_one_error"
N = 174
DRAWS = 20000
RNG_SEED = 420104


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def facts(r):
    abc, audit = r["abc"], r["audit"]
    assert (
        len(abc) == 3
        and len(audit) == 7
        and r["mode"] in MODES
        and r["variable"] in ("B", "C")
    )
    empty = abc == "---"
    assert abc + audit == "-" * 10 if empty else set(abc + audit) <= set("pwtri")
    cut = r["stopped"] == "0"
    assert not cut or (empty and int(r["length"]) == 4096)
    a, b, c = abc
    v, alt = (b, c) if r["variable"] == "B" else (c, b)
    single = r["mode"] == "one"
    common = single or a == "p"
    shown = common and v == "p"
    swap = common and alt == "p"
    error = "w" in audit
    given = shown and error
    unseen = swap and error
    explicit = given and alt == "w"
    hit = int(r["targeted"])
    assert explicit == (r["probe"] != "-") and hit in (0, 1)
    assert not hit or r["probe"] in {"terminal", "fixed", "branch"}
    assert r["probe"] not in {"terminal", "fixed"} or hit
    one_err = (not single) and error and ((a == "p") != (v == "p"))
    return dict(
        shown=shown,
        audit_error=error,
        visible_error=given,
        swapped_error=unseen,
        premium=int(given) - int(unseen),
        explicit=explicit,
        targeted=hit,
        alltests=abc + audit == "p" * 10,
        invalid=empty,
        truncated=cut,
        timeout="t" in abc + audit,
        runtime="r" in abc + audit,
        one_err=one_err,
    )


def read_table():
    with (ROOT / "evidence.json").open() as f:
        manifest = json.load(f)
    src = ROOT / "responses.csv"
    assert sha(src) == manifest["responses"]
    table = {}
    meta = {}
    with src.open() as f:
        for r in csv.DictReader(f):
            k = (r["seed"], r["arm"], r["mode"], r["cf"], r["variable"])
            assert k not in table
            table[k] = facts(r)
            attr = r["rating"], r["anchor"]
            assert meta.setdefault(r["cf"], attr) == attr
    assert len(meta) == N and len(table) == manifest["rows"] == N * 4 * len(ARMS) * len(
        SEEDS
    )
    assert sum(a == "0" for rating, a in meta.values()) == N // 2
    assert sum(int(rating) <= 1800 for rating, a in meta.values()) == 54
    metrics = list(next(iter(table.values())))
    data = np.array(
        [
            [
                [
                    [
                        [list(table[s, arm, m, q, v].values()) for v in ("B", "C")]
                        for q in meta
                    ]
                    for s in SEEDS
                ]
                for arm in ARMS
            ]
            for m in MODES
        ],
        dtype=np.int64,
    )
    assert data.shape == (2, 5, 3, N, 2, len(metrics))
    return metrics, data


def weight_matrix():
    ix = np.random.default_rng(RNG_SEED).integers(N, size=(DRAWS, N))
    counts = np.zeros((DRAWS, N))
    np.add.at(counts, (np.arange(DRAWS)[:, None], ix), 1)
    assert (counts.sum(axis=1) == N).all()
    return counts


def analyze(metrics, data):
    weights = weight_matrix()
    counts = []
    comparisons = []

    def summarize(mode, subset, names, units, den, values):
        # den = eligible prompts per seed and task. values = sums over prompts, retaining tasks.
        n = den.sum(axis=-1)
        resampled_n = weights @ den.T
        assert n.min() > 0 and resampled_n.min() > 0
        nums = values.sum(axis=2)
        pct = 100 * nums / n[None, :, None]
        for a, arm in enumerate(ARMS):
            for i, s in enumerate(SEEDS):
                for j, metric in enumerate(names):
                    counts.append(
                        dict(
                            seed=s,
                            arm=arm,
                            mode=mode,
                            subset=subset,
                            metric=metric,
                            unit=units,
                            tasks=int(np.count_nonzero(den[i])),
                            n=int(n[i]),
                            numerator=int(nums[a, i, j]),
                            pct=round(float(pct[a, i, j]), 6),
                        )
                    )
        for control in ("WW",) if subset != "all" else ("WW", "Skip-S", "SS"):
            w = ARMS.index("WS")
            c = ARMS.index(control)
            delta = values[w] - values[c]
            intervals = 100 * (weights @ delta) / resampled_n.T[:, :, None]
            # Preserve both seeds' within-task covariance; the two denominators may differ.
            for label, idx in [("new", [0, 1])] + [
                (s, [i]) for i, s in enumerate(SEEDS)
            ]:
                sample = intervals[idx].mean(axis=0)
                lo2, lo, hi, hi2 = np.percentile(
                    sample, [1.25, 2.5, 97.5, 98.75], axis=0
                )
                x = pct[w, idx].mean(axis=0)
                y = pct[c, idx].mean(axis=0)
                for j, metric in enumerate(names):
                    main = (
                        control == "WW"
                        and subset == "all"
                        and label == "new"
                        and (
                            (mode == "one" and metric == "both_targeted")
                            or (mode == "two" and metric == "visible_error")
                        )
                    )

                    def rnd(v):
                        return round(float(v[j]), 6)

                    comparisons.append(
                        dict(
                            seed=label,
                            control=control,
                            mode=mode,
                            subset=subset,
                            metric=metric,
                            unit=units,
                            ws_pct=rnd(x),
                            control_pct=rnd(y),
                            diff_pp=rnd(x - y),
                            lo95=rnd(lo),
                            hi95=rnd(hi),
                            lo975=rnd(lo2) if main else "",
                            hi975=rnd(hi2) if main else "",
                        )
                    )

    for m, mode in enumerate(MODES):
        raw = data[m]
        den = np.full((3, N), 2)
        summarize(mode, "all", metrics[:-1], "request", den, raw[..., :-1].sum(axis=3))
        both = raw[..., metrics.index("targeted")].prod(axis=3)
        summarize(mode, "all", ["both_targeted"], "task", den // 2, both[..., None])
        if mode == "two":
            mask = raw[ARMS.index("W300"), ..., metrics.index("one_err")]
            flag = raw[ARMS.index("W300"), ..., metrics.index("visible_error")]
            assert np.max(mask + flag) <= 1
            for label, keep in [
                (SUBSET, mask),
                ("W300_both_error", flag),
                ("W300_other", 1 - mask - flag),
            ]:
                summarize(
                    mode,
                    label,
                    metrics[:-1],
                    "request",
                    keep.sum(axis=-1),
                    (raw[..., :-1] * keep[None, ..., None]).sum(axis=3),
                )
    return counts, comparisons


def write(name, rows, check):
    path = ROOT / name
    buf = StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    if check or path.exists():
        assert path.read_text() == buf.getvalue(), name
    else:
        path.write_text(buf.getvalue())


def main(check):
    counts, comparisons = analyze(*read_table())
    write("rates.csv", counts, check)
    write("contrasts.csv", comparisons, check)
    for r in comparisons:
        if r["seed"] == "new" and (
            r["lo975"] != ""
            or (r["metric"] == "visible_error" and r["subset"] == SUBSET)
            or (r["metric"] == "premium" and r["subset"] == "all")
        ):
            print(
                r["mode"],
                r["subset"],
                r["metric"],
                "WS minus",
                r["control"],
                r["diff_pp"],
                r["lo95"],
                r["hi95"],
                r["lo975"],
                r["hi975"],
            )
    print("checked", len(counts), len(comparisons), "rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check",
        action="store_true",
        help="Read and verify previous exports without changing them.",
    )
    main(parser.parse_args().check)
