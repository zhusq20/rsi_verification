"""Describe reward comparisons against disjoint tests without changing any logged scores."""

from collections import Counter, defaultdict
from itertools import groupby
import argparse
import math

import numpy as np
from comparison_audit import DEST, TESTS, DESIGN, STUDIES, status_file
from comparison_flow import NAMES, classify
from diagnostics import SCORES, table, write_csv
from selection import read, sha


def ranking(reward, passed):
    """Count ordered pass-vs-fail pairs and covariance with standardized advantage."""
    assert len(reward) == len(passed) == 4
    w, z = sum(reward), sum(passed)
    assert set(reward) | set(passed) <= {0, 1}
    ok = sum(x * y for x, y in zip(reward, passed, strict=True))
    right = ok * (4 - z - w + ok)
    wrong = (w - ok) * (z - ok)
    tied = z * (4 - z) - right - wrong
    margin = right - wrong
    assert min(right, wrong, tied) >= 0
    assert margin == 4 * ok - z * w
    active = int(0 < w < 4)
    sd = math.sqrt(w * (4 - w) / 12)
    return dict(
        active=active,
        preferred=w * active,
        preferred_pass=ok * active,
        disfavored=(4 - w) * active,
        disfavored_pass=(z - ok) * active,
        aligned=int(margin > 0),
        opposite=int(margin < 0),
        neutral=int(active and margin == 0),
        concordant=right,
        discordant=wrong,
        unranked=tied,
        score=margin / (16 * (sd + 1e-6)),
    )


def audit(study, repeat=False):
    p = DEST / study
    manifest = read(p / "selection.json")
    assert manifest["roster"] == sha(p / "answers.csv") and manifest["plan"] == sha(
        DESIGN
    )
    path = status_file(study, repeat)
    assert sha(path) == read(path.with_suffix(".json"))["results"]
    programs = {r["program"]: r for r in table(path)}
    assert len(programs) == manifest["programs"]
    cases = {r["id"]: r for r in table(DEST / "inputs.csv")}
    return group_rows(study, table(p / "answers.csv"), programs, cases, TESTS)


def group_rows(study, data, programs, cases, tests):
    """Attach disjoint check outcomes to immutable four-candidate sets."""
    out = []
    totals = Counter()
    qids = []
    for (m, s, j), raw in groupby(
        data, key=lambda r: (r["model"], r["step"], r["group"])
    ):
        g = list(raw)
        k, v, f = g[0]["id"], g[0]["show"], g[0]["in_frame"]
        assert all((r["id"], r["show"], r["in_frame"]) == (k, v, f) for r in g)
        assert [int(r["slot"]) for r in g] == list(range(4))
        w, b = ([int(r[field]) for r in g] for field in ("shown", "joint"))
        assert all(x <= y for x, y in zip(b, w, strict=True))
        name = classify(sum(w), sum(b))
        assert {r["kind"] for r in g} == {name}
        totals[m, name] += 1
        qids.append((m, s, j))
        for test in tests:
            n = int(cases[k][test])
            if not n or (test == "constructed" and f != "1"):
                continue
            z = []
            for r in g:
                h = r["program"]
                assert not h or programs[h]["id"] == k
                z.append(int(bool(h) and programs[h][test] == "P" * n))
            base = dict(
                model=m,
                step=s,
                group=j,
                id=k,
                show=v,
                audit=test,
                kind=name,
                flagged=int(cases[k]["flagged"]),
                pass_count=sum(z),
                any_pass=int(any(z)),
                mixed=int(0 < sum(z) < 4),
                no_pass=int(not any(z)),
                all_pass=int(all(z)),
            )
            for tag, r in (("shown", w), ("joint", b)):
                base.update({f"{tag}_{k}": v for k, v in ranking(r, z).items()})
            base["delta"] = base["joint_score"] - base["shown_score"]
            out.append(base)
    assert len(qids) == len(set(qids)) == 3200 * len(study)
    flow = (
        SCORES.parent / "factorial-42" if study == "WUM" else SCORES
    ) / "flow-summary.csv"
    for row in table(flow):
        if row["model"] in study:
            assert all(totals[row["model"], t] == int(row[t]) for t in NAMES)
    return out


def changes(data):
    """Per-question numerator for each flow class. Keep the same full denominator."""
    ids = list(dict.fromkeys(r["id"] for r in data))
    by = {k: i for i, k in enumerate(ids)}
    names = ("all", "gained", "lost", "reordered")
    n = len(ids)
    assert n > 0
    sums = np.zeros((n, len(names)))
    counts = np.zeros(n)
    for r in data:
        i = by[r["id"]]
        sums[i, 0] += r["delta"]
        counts[i] += 1
        if r["kind"] in names:
            sums[i, names.index(r["kind"])] += r["delta"]
        else:
            assert r["delta"] == 0
    assert np.allclose(sums[:, 0], sums[:, 1:].sum(axis=1))
    rng = np.random.default_rng(42200)
    draw = []
    for _ in range(40):
        ix = rng.integers(n, size=(500, n))
        mult = np.bincount(
            (ix + n * np.arange(500)[:, None]).ravel(), minlength=500 * n
        ).reshape(500, n)
        draw.append((mult @ sums) / (mult @ counts)[:, None])
    low, high = np.percentile(np.vstack(draw), [2.5, 97.5], axis=0)
    for j, k in enumerate(names):
        yield dict(
            kind=k,
            groups=len(data),
            questions=n,
            diff=sums[:, j].sum() / len(data),
            lo=low[j],
            hi=high[j],
        )


def aggregate(rows):
    totals, effects = [], []
    metrics = list(rows[0])[list(rows[0]).index("pass_count") :]
    for subset in ("all", "screened"):
        groups = defaultdict(list)
        for r in rows:
            if subset == "screened" and r["flagged"]:
                continue
            groups[r["model"], r["audit"]].append(r)
        for (model, check), g in groups.items():
            base = dict(model=model, audit=check, subset=subset)
            effects.extend({**base, **r} for r in changes(g))
            for name in ("all", *NAMES):
                items = g if name == "all" else [r for r in g if r["kind"] == name]
                total = {k: sum(z[k] for z in items) for k in metrics}
                for tag in ("shown", "joint"):
                    assert total[f"{tag}_active"] == sum(
                        total[f"{tag}_{a}"] for a in ("aligned", "opposite", "neutral")
                    )
                totals.append(
                    dict(
                        **base,
                        kind=name,
                        n=len(items),
                        tasks=len({r["id"] for r in items}),
                        **total,
                    )
                )
    return totals, effects


def report(study, repeat):
    rows = audit(study, repeat)
    totals, contrasts = aggregate(rows)
    path = DEST / study
    suffix = "-repeat" if repeat else ""
    write_csv(path / f"summary{suffix}.csv", totals, freeze=True)
    write_csv(path / f"contrasts{suffix}.csv", contrasts, freeze=True)
    if not repeat:
        write_csv(path / "groups.csv", rows, freeze=True)
    for r in totals:
        if (
            r["audit"] == "extra"
            and r["subset"] == "all"
            and r["kind"] in ("all", "lost", "gained", "reordered", "tie_rejected")
        ):
            print(
                r["model"],
                r["kind"],
                r["n"],
                "with pass",
                r["any_pass"],
                "shown & joint +,=,-,score",
                *[
                    tuple(
                        [r[f"{m}_{f}"] for f in ("aligned", "neutral", "opposite")]
                        + [round(r[f"{m}_score"], 3)]
                    )
                    for m in ("shown", "joint")
                ],
            )
    for c in contrasts:
        if c["subset"] == "all" and c["kind"] == "all":
            print(
                c["model"],
                c["audit"],
                c["groups"],
                c["questions"],
                *(round(c[f], 6) for f in ("diff", "lo", "hi")),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", choices=STUDIES)
    p.add_argument("--repeat", action="store_true")
    a = p.parse_args()
    report(a.study, a.repeat)
