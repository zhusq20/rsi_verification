"""Separate additional candidate coverage from overall archive test quality."""

import numpy as np
from collections import Counter, defaultdict
import random

from diagnostics import RESULTS, SCORES, grade_weights, table, write_csv
from freeze import HERE, SEED
from selection import read, save, sha

DESIGN = HERE / "protocol/INCREMENTAL_zh.md"
DEST = RESULTS / "incremental"
PREFIX = RESULTS / "full-bank/first.csv"
GREEDY = RESULTS / "train-small/probe/ASRT/scores.csv"
PARTS = ("history", "current", "new", "shared", "reference_only", "neither", "excess")
AUDITS = ("strict", "intersection")


def split(history, now):
    h, z = int(history), int(now)
    assert h in (0, 1) and z in (0, 1)
    return dict(
        history=h,
        current=z,
        new=h * (1 - z),
        shared=h * z,
        reference_only=(1 - h) * z,
        neither=(1 - h) * (1 - z),
        excess=h - z,
    )


def key(r):
    return r["id"], int(r["show"])


def data():
    assert SEED == 42 and sha(GREEDY) == read(GREEDY.with_suffix(".json"))["file"]
    archive = {key(r): r for r in table(PREFIX)}
    refs = {
        (r["model"], key(r)): r
        for r in table(GREEDY)
        if key(r) in archive and r["model"] in "AS"
    }
    assert len(archive) == 420 and len(refs) == 840
    return archive, refs


def trajectory(m):
    return RESULTS / ("fixed-A" if m == "A" else f"online-42-{m}")


def choices(bank, m):
    folder = trajectory(m)
    triggers = defaultdict(set)
    for r in table(folder / "events.csv"):
        if int(r["covered"]):
            triggers[int(r["step"])].add(key(r))
    by = {key(r): r for r in table(folder / "prompt_weights.csv")}
    assert by.keys() == bank.keys()
    log = []
    probabilities = []
    for step in range(301, 401):
        current = triggers[step]
        candidates = sorted(bank)
        random.Random(f"replay-v1/42/{step}").shuffle(candidates)
        alt = sorted(candidates, key=lambda q: q not in current)
        r, t = candidates[:2], alt[:2]
        assert len(t) == len(r) == 2
        for q in sorted(set(r + t)):
            log.append(
                dict(
                    step=step,
                    id=q[0],
                    show=q[1],
                    R=int(q in r),
                    T=int(q in t),
                    rank_R=r.index(q) if q in r else "",
                    rank_T=t.index(q) if q in t else "",
                    hit=int(q in current),
                    partition="common"
                    if q in r and q in t
                    else ("R_only" if q in r else "T_only"),
                )
            )
        expected = grade_weights(bank, current)
        probabilities.append([expected[q] for q in sorted(bank)])
    p = np.array(probabilities)
    assert p.shape == (100, 420) and np.allclose(p.sum(axis=1), 2)
    counts = {a: Counter(key(r) for r in log if r[a]) for a in "RT"}
    if m == "T":
        actual = {
            (int(r["step"]), key(r)): r["partition"]
            for r in table(SCORES / "slot-membership.csv")
        }
        assert {(r["step"], key(r)): r["partition"] for r in log} == actual
    weights = {}
    for i, q in enumerate(sorted(bank)):
        assert abs(p[:, i].sum() - float(by[q]["target_expected"])) < 1.0e-8
        assert all(int(by[q][a + "_draw"]) == counts[a][q] for a in "RT")
        r, t = counts["R"][q], counts["T"][q]
        weights[q] = dict(
            uniform=200 / 420,
            priority=p[:, i].sum(),
            uniform_distinct=1 - (418 / 420) ** 100,
            priority_distinct=1 - np.prod(1 - p[:, i]),
            R=r,
            T=t,
            R_distinct=int(r > 0),
            T_distinct=int(t > 0),
        )
    return weights, log


def ratio_boot(keys, mat, weights):
    """Keep the roster and allocation fixed. Resample the common union of question IDs."""
    ids = sorted({k for k, v in keys})
    order = {k: i for i, k in enumerate(ids)}
    n = len(ids)
    y = np.zeros((n, mat.shape[1] + 1, len(weights)))
    for i, q in enumerate(keys):
        y[order[q[0]]] += np.outer(np.r_[mat[i], 1], weights[:, i])
    sums = y.sum(axis=0)
    mean = sums[:-1] / sums[-1]
    rng = np.random.default_rng(42200)
    blocks = []
    for _ in range(40):
        ix = rng.integers(n, size=(500, n))
        c = np.bincount(
            (ix + np.arange(500)[:, None] * n).ravel(), minlength=n * 500
        ).reshape(500, n)
        d = (c @ y.reshape(n, -1)).reshape(500, mat.shape[1] + 1, len(weights))
        estimates = d[:, :-1] / d[:, [-1]]
        blocks.append(estimates[:, :, 1::2] - estimates[:, :, 0::2])
    lo, hi = np.percentile(np.vstack(blocks) * 100, [2.5, 97.5], axis=0)
    return sums[:-1], sums[-1], (mean[:, 1::2] - mean[:, 0::2]) * 100, lo, hi


def analyze():
    archive, refs = data()
    keys = sorted(archive)
    meta = [(a, b, m) for a in "AS" for b in AUDITS for m in PARTS]
    y = []
    for q in keys:
        y.append([split(archive[q][b], refs[a, q][b])[m] for a, b, m in meta])
    y = np.array(y, float)
    assert np.array_equal(y[:, 0], y[:, 2] + y[:, 3])
    order = [
        "uniform",
        "priority",
        "uniform_distinct",
        "priority_distinct",
        "R",
        "T",
        "R_distinct",
        "T_distinct",
    ]
    answers, slots, breakdown, weights_out = [], [], [], []
    for m in "ASRT":
        weights, log = choices(archive, m)
        weights_out.extend(
            dict(trajectory=m, id=q[0], show=q[1], **weights[q]) for q in keys
        )
        slots.extend(dict(trajectory=m, **r) for r in log)
        w = np.array([[weights[q][k] for q in keys] for k in order])
        totals, exposure, diff, lo, hi = ratio_boot(keys, y, w)
        for col, name in enumerate(("expected", "distinct", "draw", "draw_distinct")):
            j = col * 2
            for i, (a, b, t) in enumerate(meta):
                answers.append(
                    dict(
                        trajectory=m,
                        weights=name,
                        reference=a,
                        audit=b,
                        metric=t,
                        uniform_slots=exposure[j],
                        priority_slots=exposure[j + 1],
                        uniform=totals[i, j],
                        priority=totals[i, j + 1],
                        count_gap=totals[i, j + 1] - totals[i, j],
                        diff=diff[i, col],
                        lo=lo[i, col],
                        hi=hi[i, col],
                    )
                )
        for group in ("common", "R_only", "T_only", "R", "T"):
            g = [
                r
                for r in log
                if r["partition"] == group or (group in ("R", "T") and r[group])
            ]
            if not g:
                continue
            for a in "AS":
                for b in AUDITS:
                    counts = Counter()
                    for r in g:
                        q = key(r)
                        counts.update(split(archive[q][b], refs[a, q][b]))
                    assert counts["new"] + counts["shared"] == counts["history"]
                    assert counts["new"] + counts["shared"] + counts[
                        "reference_only"
                    ] + counts["neither"] == len(g)
                    breakdown.append(
                        dict(
                            trajectory=m,
                            group=group,
                            n=len(g),
                            reference=a,
                            audit=b,
                            **counts,
                        )
                    )
    out = {}
    for name, rows in [
        ("allocation", slots),
        ("weights", weights_out),
        ("contrasts", answers),
        ("selected", breakdown),
    ]:
        path = DEST / (name + ".csv")
        write_csv(path, rows, freeze=True)
        out[name] = sha(path)
    save(
        DEST / "audit.json",
        dict(plan=sha(DESIGN), greedy=sha(GREEDY), archive=sha(PREFIX), files=out),
        freeze=True,
    )
    for r in answers:
        if (
            r["metric"] == "new"
            and r["reference"] == "A"
            and r["weights"] in ("expected", "draw")
        ):
            print(
                r["trajectory"],
                r["weights"],
                r["audit"],
                *(round(r[t], 2) for t in ("uniform", "priority", "diff", "lo", "hi")),
            )


if __name__ == "__main__":
    analyze()
