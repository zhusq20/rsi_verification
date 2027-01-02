"""Recover the original Codeforces E vs F contrasts from paired task-level rates.

Keep the original held-out protocol's bootstrap exactly, and separately use
a paired question bootstrap over the fixed seeds for the earlier panels.
"""

from collections import defaultdict

import numpy as np

from transfer_archive import DEST, DESIGN, POLICIES, RUNS, ROOT, SEEDS
from diagnostics import table, write_csv
from selection import read, save, sha

GENERALIZATION = RUNS / "generalization-01"
REPLICATES = RUNS / "tied-replications-01"
TRAIN_METRICS = ("single", "four", "audit", "full", "invalid", "timeout", "runtime")
FRESH_METRICS = ("audit", "full", "invalid", "timeout", "runtime")
PAIRS = ("E-F", "E-A", "F-A", "C-A", "C-E")


def collect():
    out = []
    inputs = {}
    old = {}
    for s, p in ROOT.items():
        marker = read(p / "complete.json")
        assert marker["steps"] == 383 and marker["checked"]
        for f, h in read(p / "results.json").items():
            assert sha(p / f) == h
        split = read(p / "eligibility.json")
        if not old:
            old = split
        assert split == old
        for r in table(p / "questions.csv"):
            key = r["id"]
            a = r["model"]
            if a == "base":
                continue
            g = split[key]
            assert r["split"] == g["split"] and r["eligible"] == str(g["eligible"])
            out.append(
                dict(
                    id=key,
                    split=r["split"],
                    eligible=int(g["eligible"]),
                    seed=s,
                    arm=a,
                    n=64,
                    **{m: int_exact(r[m], 64) for m in TRAIN_METRICS},
                )
            )
        for f in (
            "plan.json",
            "questions.csv",
            "eligibility.json",
            "results.json",
            "complete.json",
        ):
            inputs[f"{p.name}/{f}"] = sha(p / f)
    plan = read(GENERALIZATION / "plan.json")["settings"]
    marker = read(GENERALIZATION / "complete.json")
    assert marker["checked"]
    for f, h in marker["hashes"].items():
        assert sha(GENERALIZATION / f) == h
    assert plan["draws"] == 32 and plan["step"] == 383 and tuple(plan["seeds"]) == SEEDS
    assert (plan["bootstrap"], plan["bootstrap_seed"]) == (5000, 20261228)
    for r in table(GENERALIZATION / "questions.csv"):
        key = r["id"]
        assert key not in old
        out.append(
            dict(
                id=key,
                split="new",
                eligible="",
                seed=int(r["seed"]),
                arm=r["arm"],
                n=32,
                **{
                    m: int_exact(r[m], 32) if m in FRESH_METRICS else ""
                    for m in TRAIN_METRICS
                },
            )
        )
    allkeys = {(r["id"], r["seed"], r["arm"]) for r in out}
    ids = list(dict.fromkeys(r["id"] for r in out if r["split"] == "new"))
    assert (
        ids == [q["id"] for q in read(GENERALIZATION / "test.json")] and len(ids) == 251
    )
    assert len(allkeys) == len(out) == (383 + 93 + 251) * 12
    assert allkeys == {(k, s, a) for k in [*old, *ids] for s in SEEDS for a in POLICIES}
    for f in ("plan.json", "questions.csv", "complete.json", "contrasts.csv"):
        inputs[f"{GENERALIZATION.name}/{f}"] = sha(GENERALIZATION / f)
    inputs[f"{REPLICATES.name}/contrasts.csv"] = sha(REPLICATES / "contrasts.csv")
    for r in out:
        assert r["full"] <= r["audit"]
        if r["split"] != "new":
            assert r["full"] <= r["four"] <= r["single"]
    return out, inputs


def int_exact(value, n):
    y = float(value) * n
    assert 0 <= y <= n and y.is_integer()
    return int(y)


def analyse(rows):
    prior = {
        (r["split"], r["band"], r["metric"], r["contrast"]): r
        for r in table(REPLICATES / "contrasts.csv")
    }
    new = {
        (r["metric"], r["contrast"], r["seed"]): r
        for r in table(GENERALIZATION / "contrasts.csv")
    }
    buckets = defaultdict(dict)
    for r in rows:
        buckets[r["split"], "all"][r["id"], r["seed"], r["arm"]] = r
        if r["eligible"]:
            buckets[r["split"], "eligible"][r["id"], r["seed"], r["arm"]] = r
    results = []
    for (split, band), n in [
        (("train", "all"), 383),
        (("train", "eligible"), 80),
        (("test", "all"), 93),
        (("test", "eligible"), 20),
        (("new", "all"), 251),
    ]:
        data = buckets[split, band]
        keys = list(dict.fromkeys(k for k, s, a in data))
        assert len(keys) == n and len(data) == n * 12
        fresh = split == "new"
        reps, seed = (5000, 20261228) if fresh else (20000, 42200)
        weights = (
            np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), reps) / n
        )
        for m in FRESH_METRICS if fresh else TRAIN_METRICS:
            by = {
                a: np.array(
                    [
                        [data[k, s, a][m] / data[k, s, a]["n"] for k in keys]
                        for s in SEEDS
                    ]
                )
                for a in POLICIES
            }
            for pair in PAIRS:
                a, b = pair.split("-")
                d = by[a] - by[b]
                # Same question resample for every training seed, then take their mean.
                x = d.mean(axis=0)
                lo, hi = np.percentile(weights @ x, [2.5, 97.5])
                if fresh:
                    ref = new[m, pair, "mean"]
                    assert np.allclose(
                        [float(ref[k]) for k in ("diff", "lo", "hi", "seed_sd")],
                        [x.mean(), lo, hi, d.mean(axis=1).std(ddof=1)],
                        rtol=0,
                        atol=1e-12,
                    )
                    for i, s in enumerate(SEEDS):
                        assert (
                            abs(d[i].mean() - float(new[m, pair, str(s)]["diff"]))
                            < 1e-12
                        )
                else:
                    ref = prior[split, band, m, pair]
                    assert np.allclose(
                        [float(ref["seed" + str(s)]) for s in SEEDS],
                        d.mean(axis=1),
                        rtol=0,
                        atol=1e-12,
                    )
                    assert abs(x.mean() - float(ref["mean"])) < 1e-12
                results.append(
                    dict(
                        split=split,
                        band=band,
                        tasks=n,
                        draws=data[keys[0], 42, "A"]["n"],
                        metric=m,
                        contrast=pair,
                        left=100 * by[a].mean(),
                        right=100 * by[b].mean(),
                        **{
                            "pp" + str(s): 100 * d[i].mean()
                            for i, s in enumerate(SEEDS)
                        },
                        pp=100 * x.mean(),
                        lo=100 * lo,
                        hi=100 * hi,
                        sd=100 * d.mean(axis=1).std(ddof=1),
                        resamples=reps,
                        rng_seed=seed,
                    )
                )
    return results


if __name__ == "__main__":
    rows, inputs = collect()
    out = analyse(rows)
    write_csv(DEST / "endpoints.csv", rows, freeze=True)
    write_csv(DEST / "effects.csv", out, freeze=True)
    save(
        DEST / "endpoints.json",
        dict(
            plan=sha(DESIGN),
            inputs=inputs,
            outputs={
                name: sha(DEST / name) for name in ("endpoints.csv", "effects.csv")
            },
        ),
        freeze=True,
    )
    for r in out:
        if r["contrast"] == "E-F" and r["metric"] in ("single", "audit", "full"):
            print(
                r["split"],
                r["band"],
                r["metric"],
                *(
                    round(r[key], 2)
                    for key in (
                        "left",
                        "right",
                        "pp42",
                        "pp142",
                        "pp242",
                        "pp",
                        "lo",
                        "hi",
                    )
                ),
            )
