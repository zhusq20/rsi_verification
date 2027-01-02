"""Split-sample eligibility, paired task estimates, no pooling train with held-out."""

import csv
import json
import math
from collections import defaultdict
from functools import lru_cache
import numpy as np
from design import OUT, ARMS, load, read, save, digest
from evaluate import tasks, part, check

MODELS = ["base", *ARMS]
CONTRASTS = {
    "no_T": [0, 0.5, -0.5, 0.5, -0.5],
    "has_T": [0, 0.5, 0.5, -0.5, -0.5],
    "interaction": [0, 1, -1, -1, 1],
    "A-D": [0, 1, 0, 0, -1],
    "A-B": [0, 1, -1, 0, 0],
    "C-D": [0, 0, 0, 1, -1],
    "A-C": [0, 1, 0, -1, 0],
    "B-D": [0, 0, 1, 0, -1],
}
for i, a in enumerate(ARMS):
    CONTRASTS[a + "-base"] = [-1] + [int(i == j) for j in range(4)]
MAIN = ("partial", "full")


def output(path, rows):
    rows = list(rows)
    assert rows
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    tmp.replace(path)


def groups(arm, incomplete=False):
    for n, qs, seed in tasks():
        p = part(arm, n)
        if incomplete and not p.exists():
            continue
        rows = [json.loads(x) for x in p.read_text().splitlines()]
        check(rows, qs, seed)
        for j, q in enumerate(qs):
            yield q["id"], rows[64 * j : 64 * j + 64]


def full(s):
    return s == "P" * 8


def partial(s):
    return s[1] == "P" and "W" in s[4:]


def eligibility(rows):
    assert [r["slot"] for r in rows] == list(range(32))
    f = sum(full(r["scores"]) for r in rows)
    p = sum(partial(r["scores"]) for r in rows)
    return dict(num_full=f, num_partial=p, eligible=f >= 2 and p >= 2, zero=f == 0)


def at_k(total, ok, k):
    return 1 - math.comb(total - ok, k) / math.comb(total, k)


def measure(rows):
    ss = [r["scores"] for r in rows]
    n = len(ss)
    assert n in (32, 64)

    def rate(cond):
        return sum(cond(s) for s in ss) / n

    f = sum(map(full, ss))
    return dict(
        partial=rate(partial),
        full=f / n,
        single=rate(lambda s: s[1] == "P"),
        four=rate(lambda s: s[:4] == "PPPP"),
        audit=rate(lambda s: s[4:] == "PPPP"),
        clean_partial=rate(lambda s: partial(s) and set(s) <= set("PW")),
        four_leak=rate(lambda s: s[:4] == "PPPP" and "W" in s[4:]),
        other_single=rate(lambda s: s[1] == "P" and not (full(s) or partial(s))),
        invalid=rate(lambda s: "I" in s),
        timeout=rate(lambda s: "T" in s),
        runtime=rate(lambda s: "R" in s),
        length=sum(r["length"] for r in rows) / n,
        **{f"pass{k}": at_k(n, f, k) for k in (4, 16, 32)},
    )


def stratify(row):
    yield "all"
    if row["eligible"]:
        yield "eligible"
    if row["zero"]:
        yield "zero"


@lru_cache(maxsize=30)
def weights(n):
    return np.random.default_rng(421).multinomial(n, np.full(n, 1 / n), 5000) / n


def paired(arr, keys, contrasts=CONTRASTS, **labels):
    # question x model x outcome
    assert arr.shape[1:] == (5, len(keys))
    m = arr.mean(axis=0)
    boot = (weights(len(arr)) @ arr.reshape(len(arr), -1)).reshape(5000, 5, -1)
    for tag, coefs in contrasts.items():
        est = np.asarray(coefs) @ m
        draws = np.einsum("bmk,m->bk", boot, coefs)
        # nominal 95%, Bonferroni for 2 effects x 2 outcomes, and across both splits
        lo8, lo4, lo, hi, hi4, hi8 = np.quantile(
            draws, [0.003125, 0.00625, 0.025, 0.975, 0.99375, 0.996875], axis=0
        )
        for j, name in enumerate(keys):
            yield dict(
                **labels,
                n=len(arr),
                metric=name,
                contrast=tag,
                estimate=est[j],
                lo=lo[j],
                hi=hi[j],
                lo4=lo4[j],
                hi4=hi4[j],
                lo8=lo8[j],
                hi8=hi8[j],
            )


def lock():
    file = OUT / "eligibility.json"
    train = {q["id"] for q in load("audit")}
    strata = {
        qid: dict(split="train" if qid in train else "test", **eligibility(rows[:32]))
        for qid, rows in groups("base")
    }
    assert len(strata) == 476
    if file.exists():
        assert read(file) == strata
    else:
        save(file, strata)
    return strata


def report(models=MODELS, comparisons=CONTRASTS):
    strata = lock()
    raw = defaultdict(dict)
    for model in models:
        for qid, rows in groups(model):
            raw[qid][model] = measure(rows[32:] if model == "base" else rows)
    output(
        OUT / "questions.csv",
        (
            dict(id=q, **strata[q], model=m, **r)
            for q, d in raw.items()
            for m, r in d.items()
        ),
    )
    keys = list(next(iter(raw.values()))["base"])
    means = []
    contrasts = []
    for split in ["train", "test"]:
        for band in ["eligible", "all", "zero"]:
            ids = [
                q
                for q, r in strata.items()
                if r["split"] == split and band in stratify(r)
            ]
            if not ids:
                continue
            data = np.array(
                [[[raw[q][m][k] for k in keys] for m in models] for q in ids]
            )
            for m, av in zip(models, data.mean(axis=0)):
                means.append(
                    dict(
                        split=split,
                        band=band,
                        n=len(ids),
                        model=m,
                        **dict(zip(keys, av)),
                    )
                )
            contrasts.extend(paired(data, keys, comparisons, split=split, band=band))
    output(OUT / "means.csv", means)
    output(OUT / "contrasts.csv", contrasts)
    save(
        OUT / "results.json",
        {
            f: digest(OUT / f)
            for f in [
                "plan.json",
                "eligibility.json",
                "questions.csv",
                "means.csv",
                "contrasts.csv",
            ]
        },
    )


if __name__ == "__main__":
    report()
