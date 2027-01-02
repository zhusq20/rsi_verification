"""Filter prior submissions on fixed requests. Never write a new training bank."""

from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean
import math

import numpy as np

from diagnostics import RESULTS, write_csv, table
from freeze import HERE
from selection import sha, save
from transfer_archive import DEST as CF, SEEDS, POLICIES, HISTORY, REQUESTS, exposure

DESIGN = HERE / "protocol/SCREEN_zh.md"
DEST = RESULTS / "screens"


def transition(p, b):
    # 0 is abstention. 1 fails the held-out checks. 2 passes them.
    assert p in (1, 2) and b in (0, 1, 2)
    return dict(
        n=1,
        original=int(p == 2),
        covered=int(b > 0),
        accepted=int(b == 2),
        rejected=int(b == 1),
        lost=int(p == 2 and b != 2),
        gained=int(p == 1 and b == 2),
        lost_abstain=int(p == 2 and b == 0),
        lost_change=int(p == 2 and b == 1),
        skip_bad=int(p == 1 and b == 0),
    )


def check_rates(x):
    assert math.isclose(x["accepted"], x["original"] + x["gained"] - x["lost"])
    assert math.isclose(x["lost"], x["lost_change"] + x["lost_abstain"])
    assert math.isclose(x["covered"], x["accepted"] + x["rejected"])
    assert math.isclose(x["covered"] + x["lost_abstain"] + x["skip_bad"], x["n"])
    x["precision"] = x["accepted"] / x["covered"]
    x["old_precision"] = x["original"] / x["n"]
    x["net"] = x["accepted"] - x["original"]
    return x


def candidates():
    archive = {r["program"]: r for r in table(RESULTS / "archive/checks.csv")}
    original = table(RESULTS / "legal/choices.csv")
    groups = defaultdict(list)
    for r in original:
        a = archive[r["program"]]
        assert (
            a["id"] == r["id"]
            and a["strict"] == r["strict"]
            and a["public"] == r["public"]
        )
        r = dict(r, tests=a["statuses"][-10:])
        assert len(r["tests"]) == 10
        groups[r["id"], int(r["show"])].append(r)
    assert len(groups) == 126 and len(original) == 574
    assert sum(int(rs[0]["visits"]) for rs in groups.values()) == 363
    for k, rs in groups.items():
        rs.sort(key=lambda r: (int(r["step"]), int(r["slot"])))
        assert rs[0]["first"] == "1" and len({r["visits"] for r in rs}) == 1
    return groups


def screen(records, count, audit):
    answer = Counter()
    n = 0
    for subset in combinations(range(10), count):
        idx = next(
            (
                j
                for j, r in enumerate(records)
                if all(r["tests"][i] == "P" for i in subset)
            ),
            None,
        )
        result = 0 if idx is None else 1 + int(records[idx][audit])
        answer.update(transition(1 + int(records[0][audit]), result))
        answer["changed_program"] += int(idx is not None and idx > 0)
        n += 1
    assert n == math.comb(10, count)
    return {k: v / n for k, v in answer.items()}


def cluster(items):
    by = defaultdict(list)
    for r in items:
        by[r["id"]].append(r)
    assert len(by) == 85
    metrics = ("n", "original", "covered", "accepted")
    base = np.array(
        [[sum(r[k] * r["visits"] for r in g) for k in metrics] for g in by.values()]
    )

    def rates(q):
        n, old, covered, passed = q.T
        return (
            np.stack(
                (
                    covered / n,
                    passed / n,
                    (passed - old) / n,
                    passed / covered,
                    passed / covered - old / n,
                ),
                axis=1,
            )
            * 100
        )

    rng = np.random.default_rng(42200)
    n = len(by)
    samples = []
    for _ in range(40):
        ix = rng.integers(n, size=(500, n))
        samples.append(rates(base[ix].sum(axis=1)))
    lo, hi = np.percentile(np.concatenate(samples, axis=0), [2.5, 97.5], axis=0)
    value = rates(base.sum(axis=0, keepdims=True))[0]
    return [
        dict(metric=m, value=value[i], lo=lo[i], hi=hi[i])
        for i, m in enumerate(
            ("covered", "pass", "pass_difference", "precision", "precision_difference")
        )
    ]


def codecontests():
    prompts = candidates()
    items, totals, bands = [], [], []
    for label in ("public_small", "small"):
        for m in range(11):
            base = dict(audit=label, added=m)
            obs = []
            total = Counter()
            for (k, display), choices in prompts.items():
                visits = int(choices[0]["visits"])
                r = screen(choices, m, label)
                obs.append(dict(**base, id=k, show=display, visits=visits, **r))
                total.update({key: v * visits for key, v in r.items()})
            items.extend(obs)
            row = dict(**base, **check_rates(dict(total)))
            totals.append(row)
            if label == "public_small" and m in (0, 1, 2, 4, 10):
                print(
                    m,
                    *(
                        round(row[k], 2)
                        for k in (
                            "covered",
                            "accepted",
                            "rejected",
                            "gained",
                            "lost",
                            "lost_change",
                            "precision",
                        )
                    ),
                )
            bands.extend({**base, **r} for r in cluster(obs))
    for name, rows in [("prompt", items), ("summary", totals), ("intervals", bands)]:
        write_csv(DEST / f"{name}.csv", rows, freeze=True)


def cf_values(raw, other):
    history = defaultdict(list)
    requests = defaultdict(set)
    for r in raw:
        k, step = r["id"], int(r["step"])
        if step in HISTORY:
            for j, (x, a) in enumerate(
                zip(r["scores"].split(), r["audit"].split(), strict=True)
            ):
                if x[1] == x[other] == "P":
                    history[k].append((int(x == "PPPP"), int(a[-4:] == "PPPP")))
        elif step in REQUESTS:
            if int(r["n_weak"]) == 4 and not any(
                x[other] == "P" for x in r["scores"].split()
            ):
                requests[step].add(k)
    weights = Counter()
    visits = Counter()
    for t in REQUESTS:
        visits.update(requests[t])
        covered = requests[t] & history.keys()
        a, b = exposure(len(history), len(covered), 2)
        weights.update({k: a if k in covered else b for k in history})
    assert math.isclose(sum(weights.values()), 2 * len(REQUESTS))
    out = []
    for k, group in history.items():
        idx = next((j for j, item in enumerate(group) if item[0]), None)
        after = 0 if idx is None else group[idx][1] + 1
        vals = transition(group[0][1] + 1, after)
        out.append(
            dict(
                id=k,
                visits=visits[k],
                weight=weights[k],
                **vals,
                changed_program=int(idx is not None and idx > 0),
            )
        )
    average = mean(g[0][1] for g in history.values())
    selected = sum(weights[k] * g[0][1] for k, g in history.items()) / (
        len(REQUESTS) * 2
    )
    total = dict(
        requested=sum(visits.values()),
        bank=len(history),
        uniform=average,
        priority=selected,
        gap=(selected - average) * 100,
    )
    return out, total


def codeforces():
    by, items, summary = [], [], []
    for seed in SEEDS:
        for arm in POLICIES:
            raw = table(CF / f"groups-{seed}-{arm}.csv")
            keys = dict(arm=arm, seed=seed)
            basic, agg = [], Counter()
            for extra in (0, 2, 3):
                rows, out = cf_values(raw, extra)
                items.extend(dict(**keys, extra=extra + 1, **z) for z in rows)
                total = Counter()
                for r in rows:
                    total.update(
                        {
                            k: v * r["visits"]
                            for k, v in r.items()
                            if k not in ("id", "visits", "weight")
                        }
                    )
                agg.update(total)
                basic.append(out)
                by.append(
                    dict(**keys, extra=extra + 1, **out, **check_rates(dict(total)))
                )
            values = check_rates(dict(agg))
            row = dict(
                **keys,
                requested=sum(r["requested"] for r in basic),
                gap=mean(r["gap"] for r in basic),
                **values,
            )
            summary.append(row)
            print(
                seed,
                arm,
                *(
                    round(row[k], 2)
                    for k in (
                        "n",
                        "original",
                        "covered",
                        "accepted",
                        "lost",
                        "gained",
                        "gap",
                    )
                ),
            )
    for name, rows in [("prompt", items), ("by-test", by), ("summary", summary)]:
        write_csv(DEST / f"cf-{name}.csv", rows, freeze=True)


if __name__ == "__main__":
    codecontests()
    codeforces()
    save(
        DEST / "proof.json",
        dict(
            plan=sha(DESIGN),
            outputs={
                f"{stem}.csv": sha(DEST / f"{stem}.csv")
                for stem in (
                    "cf-by-test",
                    "cf-prompt",
                    "cf-summary",
                    "intervals",
                    "prompt",
                    "summary",
                )
            },
        ),
        freeze=True,
    )
