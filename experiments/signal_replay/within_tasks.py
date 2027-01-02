"""Within-question, across-display associations. No outcome enters the archive."""

import argparse
from collections import Counter, defaultdict

import numpy as np

from diagnostics import RESULTS, table, write_csv
from freeze import HERE
from selection import read, save, sha

DESIGN = HERE / "protocol/WITHIN_TASK_zh.md"
DEST = RESULTS / "by-display"
SCORES = RESULTS / "train-small/probe"
SOURCES = {
    42: SCORES / "WUM/scores.csv",
    142: SCORES / "s142/SWUM/scores.csv",
    242: SCORES / "s242/SWUM/scores.csv",
}
METRICS = (
    "intersection",
    "extra10",
    "small",
    "strict",
    "joint",
    "literal",
    "same_code",
    "invalid",
    "cutoff",
)


def key(row):
    return row["id"], int(row["show"])


def collection(paths):
    outcome = {}
    context = {}
    for path in paths:
        assert sha(path) == read(path.with_suffix(".json"))["file"]
        for r in table(path):
            q = key(r)
            name = r["model"]
            assert (name, q) not in outcome
            assert context.setdefault(q, r["stratum"]) == r["stratum"]
            outcome[name, q] = np.array([int(r[k]) for k in METRICS], float)
    assert len(context) == 800
    assert set(Counter(m for m, q in outcome).values()) == {800}
    return context, outcome


def prepare(stage):
    inputs = [SCORES / "ASRT/scores.csv"]
    if stage == "pilot":
        models, seeds = "ASRT", [42]
    elif stage == "controls":
        models, seeds = "WUMS", [42]
        inputs.append(SOURCES[42])
    elif stage == "replicas":
        models, seeds = "WUMS", [42, 142, 242]
        inputs.append(SOURCES[42])
    else:
        raise ValueError(stage)
    ctx, out = collection(inputs)
    values = {("42", m): {q: out[m, q] for q in ctx} for m in models}
    ref = {q: out["A", q] for q in ctx}
    for seed in seeds[1:]:
        src = SOURCES[seed]
        ids, new = collection([src])
        assert ids == ctx
        inputs.append(src)
        for m in models:
            values[str(seed), m] = {q: new[m, q] for q in ctx}
    if len(seeds) > 1:
        for m in models:
            values["all", m] = {
                q: np.mean([values[str(s), m][q] for s in seeds], axis=0) for q in ctx
            }
    return inputs, ctx, ref, values


def structure(ctx, path, weights, events):
    old = {key(r): r for r in table(path)}
    fixed = {key(r): r for r in table(weights)}
    failed = Counter(key(r) for r in table(events))
    assert len(old) == len(fixed) == 420 and old.keys() == fixed.keys()
    assert sum(failed.values()) == 1498 and set(failed) <= set(ctx)
    assert all(int(r["covered"]) == failed[q] for q, r in fixed.items())
    assert {q for q, val in ctx.items() if val == "requested"} == set(old).intersection(
        failed
    )
    groups = defaultdict(list)
    n = Counter()
    for prior in ("public_small", "strict"):
        for k in sorted({k for k, v in ctx}):
            ps = [(k, 0), (k, 1)]

            def status(q):
                return int(old[q][prior]) if q in old else -1

            a, b = sorted(ps, key=status, reverse=True)
            x, y = status(a), status(b)
            n[prior, x, y] += 1
            if x != y:
                label = {
                    (1, 0): "pass_fail",
                    (1, -1): "pass_absent",
                    (0, -1): "fail_absent",
                }[x, y]
                groups[prior, label].append((a, b))
    design = [
        dict(prior=t, first=x, second=y, questions=v)
        for (t, x, y), v in sorted(n.items())
    ]
    extra = {
        q: np.array(
            [failed[q] / 4, float(fixed[q]["target_expected"]) if q in fixed else 0.0]
        )
        for q in ctx
    }
    assert len(groups["public_small", "pass_fail"]) == 11
    assert len(groups["strict", "pass_fail"]) == 14
    return groups, design, extra


def summary(stage):
    paths, ctx, ref, vals = prepare(stage)
    meta = [
        RESULTS / "full-bank/first.csv",
        RESULTS / "fixed-A/prompt_weights.csv",
        RESULTS / "fixed-A/events.csv",
    ]
    groups, design, extra = structure(ctx, *meta)
    details, results = [], []
    for (prior, label), pairs in groups.items():
        n = len(pairs)
        rng = np.random.default_rng(42200)
        ix = rng.integers(n, size=(20000, n))
        draws = (
            np.bincount(
                (ix + n * np.arange(20000)[:, None]).ravel(), minlength=20000 * n
            ).reshape(20000, n)
            / n
        )

        def store(seed, arm, change, source, metrics):
            sides = np.array([[source[a], source[b]] for a, b in pairs])
            if change:
                sides -= np.array([[ref[a], ref[b]] for a, b in pairs])
            units = sides[:, 0] - sides[:, 1]
            scale = np.array([1 if t == "slots" else 100 for t in metrics])
            lo, hi = np.percentile((draws @ units) * scale, [2.5, 97.5], axis=0)
            for j, t in enumerate(metrics):
                d = units[:, j]
                common = dict(
                    prior=prior,
                    group=label,
                    seed=seed,
                    model=arm,
                    change=int(change),
                    metric=t,
                )
                results.append(
                    dict(
                        **common,
                        n=n,
                        first=sides[:, 0, j].sum(),
                        second=sides[:, 1, j].sum(),
                        higher=int((d > 1.0e-12).sum()),
                        lower=int((d < -1.0e-12).sum()),
                        diff=d.mean() * scale[j],
                        lo=lo[j],
                        hi=hi[j],
                    )
                )
                for i, (a, b) in enumerate(pairs):
                    details.append(
                        dict(
                            **common,
                            id=a[0],
                            first_show=a[1],
                            second_show=b[1],
                            first=sides[i, 0, j],
                            second=sides[i, 1, j],
                            diff=d[i],
                        )
                    )

        store("42", "fixed_A", False, extra, ("trigger", "slots"))
        for (s, m), values in vals.items():
            store(s, m, False, values, METRICS)
            if m != "A":
                store(s, m, True, values, METRICS)
    root = DEST / stage
    for name, rows in (("groups", design), ("contrasts", results), ("pairs", details)):
        write_csv(root / f"{name}.csv", rows, freeze=True)
    save(
        root / "sources.json",
        dict(
            design=sha(DESIGN),
            sources={str(p.relative_to(RESULTS)): sha(p) for p in paths + meta},
            freeze={f.name: sha(f) for f in sorted(root.glob("*.csv"))},
        ),
        freeze=True,
    )
    for r in results:
        if r["group"] == "pass_fail" and not r["change"] and r["seed"] in ("all", "42"):
            if r["metric"] in ("intersection", "trigger", "slots") or (
                r["model"] == "S" and r["metric"] in ("extra10", "small")
            ):
                print(
                    r["prior"],
                    r["model"],
                    r["metric"],
                    r["n"],
                    r["first"],
                    r["second"],
                    *(round(r[k], 3) for k in ("diff", "lo", "hi")),
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("pilot", "controls", "replicas"))
    summary(ap.parse_args().stage)
