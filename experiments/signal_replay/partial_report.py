"""Can fractions or a single new input separate programs rejected by both binary rules?"""

from collections import Counter, defaultdict
from itertools import permutations
from math import sqrt

import numpy as np
from diagnostics import RESULTS, table, write_csv
from freeze import original
from partial_credit import TYPES, ARMS, DEST, SPEC, SMALL, frozen, library
from selection import sha, read, save

PAIRS = tuple(permutations(TYPES, 2))
ESTIMATES = (
    "active",
    "joint_active",
    "aligned",
    "opposite",
    "neutral",
    "D",
    "single_active",
    "single_D",
    "oracle_D",
    "heldout_span",
)
BLOCKS = ("first", "repeat", "both")


def advantage(counts, n):
    """The empirical sample SD of the four fractions, including the training epsilon."""
    assert n > 0 and len(counts) == 4 and min(counts) >= 0 and max(counts) <= n
    centered = [4 * x - sum(counts) for x in counts]
    raw = sqrt(sum(x * x for x in centered) / 3)
    return [x / (raw + 4 * n * 1.0e-6) for x in centered]


def direction(r, n, z, m):
    assert n > 0 and m > 0 and len(r) == len(z) == 4
    dot = 4 * sum(a * b for a, b in zip(r, z, strict=True)) - sum(r) * sum(z)
    centered = [4 * x - sum(r) for x in r]
    value = dot / (4 * m * (sqrt(sum(x * x for x in centered) / 3) + 4 * n * 1.0e-6))
    return int(dot > 0) - int(dot < 0), value


def info(status):
    """The four vectors have equal length and may represent any finite test panel."""
    assert len(status) == 4 and len({len(x) for x in status}) == 1
    n = len(status[0])
    tests = [tuple(int(v == "P") for v in x) for x in zip(*status, strict=True)]
    counts = [s.count("P") for s in status]
    splits = Counter(x for x in tests if 0 < sum(x) < 4)
    diverse = sum(splits.values())
    active = int(min(counts) != max(counts))
    assert int(bool(diverse)) >= active
    return dict(
        n=n,
        counts=counts,
        split=splits,
        active=active,
        separable=int(diverse > 0),
        variable_cases=diverse,
        single_active=diverse / n if n else 0.0,
        all_pass=sum(c == n for c in counts) if n else 0,
        pass_fraction=sum(counts) / (4 * n) if n else 0,
    )


def measure(x, y):
    """Direction uses integers. D uses exact within-group normalization of each design."""
    r, n = x["counts"], x["n"]
    z, m = y["counts"], y["n"]
    assert n and m
    sign, d = direction(r, n, z, m)
    active = x["active"]
    joint = active * y["active"]
    assert not sign or joint
    single = sum(cnt * direction(v, 1, z, m)[1] for v, cnt in x["split"].items()) / n
    ceiling = sqrt(3) * sqrt(sum((4 * i - sum(z)) ** 2 for i in z)) / (16 * m)
    assert abs(d) <= ceiling + 1e-12 and abs(single) <= ceiling + 1e-12
    return dict(
        active=active,
        joint_active=joint,
        aligned=int(sign > 0),
        opposite=int(sign < 0),
        neutral=int(active and not sign),
        D=d,
        single_active=x["single_active"],
        single_D=single,
        oracle_D=ceiling,
        heldout_span=(max(z) - min(z)) / m,
    )


def labels(rows):
    from monitor import terminal

    target = DEST / "literal.csv"
    if not target.exists():
        pool, _ = original()
        programs = library(rows)
        memo = {h: terminal(c) for h, (k, c) in programs.items()}
        result = []
        for i in range(0, len(rows), 4):
            g = rows[i : i + 4]
            k, j = g[0]["id"], int(g[0]["show"])
            y = pool[k]["pair"][j][1].split()
            result.append(
                dict(
                    model=g[0]["model"],
                    step=g[0]["step"],
                    id=k,
                    show=j,
                    direct=sum(memo[r["program"]] == y for r in g),
                )
            )
        write_csv(target, result, freeze=True)
    by = {
        (r["model"], r["step"], r["id"], r["show"]): int(r["direct"])
        for r in table(target)
    }
    assert len(by) == 7647
    for m in "ASRT":
        lookup = RESULTS / ("fixed-A" if m == "A" else f"online-42-{m}")
        for r in table(lookup / "events.csv"):
            assert by[m, r["step"], r["id"], r["show"]] == int(r["direct"])
    return by


def sets():
    plan = read(DEST / "plan.json")
    assert plan["spec"] == sha(SPEC) and plan["roster"] == sha(DEST / "roster.csv")
    tables = []
    for path in [DEST / "checks.csv", DEST / "checks-repeat.csv"]:
        meta = read(path.with_suffix(".json"))
        assert meta["plan"] == sha(DEST / "plan.json") and meta["results"] == sha(path)
        tables.append({r["program"]: r for r in table(path)})
    a, b = tables
    assert a.keys() == b.keys() and len(a) == 27798
    both = {}
    changes = Counter()
    for h, row in a.items():
        assert row["id"] == b[h]["id"]
        record = dict(id=row["id"], program=h)
        for k in TYPES:
            v = row[k]
            w = b[h][k]
            changes[k + "_status"] += sum(x != y for x, y in zip(v, w, strict=True))
            changes[k + "_binary"] += sum(
                (x == "P") != (y == "P") for x, y in zip(v, w, strict=True)
            )
            changes[k + "_conjunction"] += int((set(v) <= {"P"}) != (set(w) <= {"P"}))
            record[k] = "".join(
                "P" if x == y == "P" else "-" for x, y in zip(v, w, strict=True)
            )
        both[h] = record
    return dict(zip(BLOCKS, (a, b, both), strict=True)), changes


def exp_groups(rows, by, status):
    flagged = {r["id"] for r in table(SMALL / "inputs.csv") if int(r["flagged"])}
    archive = {(r["id"], r["show"]) for r in table(RESULTS / "bank.csv")}
    assert len(archive) == 420 and len(flagged) == 28
    for i in range(0, len(rows), 4):
        g = rows[i : i + 4]
        m, t, k, j = [g[0][f] for f in ("model", "step", "id", "show")]
        assert [int(r["slot"]) for r in g] == list(range(4))
        assert all(
            (r["model"], r["step"], r["id"], r["show"]) == (m, t, k, j) for r in g
        )
        ids = [r["program"] for r in g]
        assert all(status[h]["id"] == k for h in ids)
        meta = dict(
            model=m,
            step=int(t),
            id=k,
            show=int(j),
            flagged=int(k in flagged),
            direct=by[m, t, k, j],
            covered=int((k, j) in archive),
            distinct=len(set(ids)),
        )
        panels = {z: info([status[h][z] for h in ids]) for z in TYPES}
        yield meta, panels


def one(rows, by, status):
    items = []
    contrasts = []
    for meta, sides in exp_groups(rows, by, status):
        out = dict(meta)
        for name, panel in sides.items():
            for k, v in panel.items():
                if k not in ("counts", "split"):
                    out[name + "_" + k] = v
        out.update(
            any_input=int(any(t["separable"] for t in sides.values())),
            any_fraction=int(any(t["active"] for t in sides.values())),
            generated_or_small=int(
                sides["extra"]["separable"] or sides["small"]["separable"]
            ),
        )
        items.append(out)
        for a, b in PAIRS:
            if sides[a]["n"] and sides[b]["n"]:
                contrasts.append(
                    dict(**meta, source=a, audit=b, **measure(sides[a], sides[b]))
                )
    return items, contrasts


def strata(xs):
    yield "all", xs
    yield "screened", [r for r in xs if not r["flagged"]]
    for k, f in (
        ("all_literal", lambda t: t["direct"] == 4),
        ("other", lambda t: t["direct"] != 4),
        ("archive", lambda t: t["covered"]),
        ("absent", lambda t: not t["covered"]),
    ):
        yield k, [r for r in xs if f(r)]
    for i in range(4):
        yield f"quarter_{i + 1}", [r for r in xs if (r["step"] - 301) // 25 == i]


def cluster(xs):
    """Paired resampling with repeated visits kept in the same question."""
    ids = sorted({r["id"] for r in xs})
    n = len(ids)
    by = {k: i for i, k in enumerate(ids)}
    arr = np.zeros((n, len(ESTIMATES) + 1))
    for r in xs:
        arr[by[r["id"]]] += [r[f] for f in ESTIMATES] + [1]
    rng = np.random.default_rng(42200)
    draws = []
    for i in range(40):
        x = rng.integers(n, size=(500, n))
        w = np.bincount(
            (x + np.arange(500)[:, None] * n).ravel(), minlength=500 * n
        ).reshape(500, n)
        a = w @ arr
        draws.append(a[:, :-1] / a[:, [-1]])
    lower, upper = np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0)
    return {
        k + s: v
        for s, y in [("_lo", lower), ("_hi", upper)]
        for k, v in zip(ESTIMATES, y, strict=True)
    }


def classify(items, contrasts, mode):
    groups = defaultdict(list)
    for r in items:
        groups[r["model"]].append(r)
    assert set(groups) == set(ARMS) and len(groups["S"]) == 905
    descriptive = []
    details = []
    for arm, ys in groups.items():
        for label, rs in strata(ys):
            if not rs or (mode != "first" and label != "all"):
                continue
            row = dict(
                run=mode,
                model=arm,
                subset=label,
                n=len(rs),
                tasks=len({r["id"] for r in rs}),
            )
            row.update(
                {
                    k: sum(r[k] for r in rs)
                    for k in ("any_input", "any_fraction", "generated_or_small")
                }
            )
            for a in TYPES:
                part = [r for r in rs if r[a + "_n"]]
                row[a + "_groups"] = len(part)
                for k in ("separable", "active", "single_active", "pass_fraction"):
                    row[a + "_" + k] = sum(r[a + "_" + k] for r in part)
                row[a + "_cancellations"] = row[a + "_separable"] - row[a + "_active"]
                row[a + "_mixed"] = sum(0 < r[a + "_all_pass"] < 4 for r in part)
            descriptive.append(row)
    by = defaultdict(list)
    for r in contrasts:
        by[r["model"], r["source"], r["audit"]].append(r)
    for (m, a, b), ys in by.items():
        for label, rs in strata(ys):
            if not rs or (mode != "first" and label != "all"):
                continue
            n = len(rs)
            stats = dict(
                run=mode,
                model=m,
                source=a,
                audit=b,
                subset=label,
                n=n,
                tasks=len({r["id"] for r in rs}),
            )
            for k in ESTIMATES:
                stats[k] = sum(r[k] for r in rs)
                stats["mean_" + k] = stats[k] / n
            assert (
                stats["aligned"] + stats["opposite"] + stats["neutral"]
                == stats["active"]
            )
            assert stats["aligned"] + stats["opposite"] <= stats["joint_active"]
            if (
                mode == "first"
                and label in ("all", "screened")
                and (m == "S" or (a, b) == ("extra", "small"))
            ):
                stats.update(cluster(rs))
            for f in ESTIMATES:
                for limit in ("_lo", "_hi"):
                    stats.setdefault(f + limit, "")
            details.append(stats)
    return descriptive, details


def main():
    rows, refs = frozen()
    assert refs == read(DEST / "plan.json")["refs"]
    by = labels(rows)
    grade, changes = sets()
    summaries = []
    aligned = []
    files = []

    def export(key, group):
        p = DEST / (key + ".csv")
        write_csv(p, group)
        files.append(p)

    for mode, status in grade.items():
        items, contrasts = one(rows, by, status)
        overall, parts = classify(items, contrasts, mode)
        if mode == "first":
            export("groups", items)
            export("measurements", contrasts)
        summaries.extend(overall)
        aligned.extend(parts)
    export("summary", summaries)
    export("alignment", aligned)
    save(
        DEST / "audit.json",
        dict(
            meta=sha(DEST / "plan.json"),
            literal=sha(DEST / "literal.csv"),
            checked=[sha(DEST / k) for k in ("checks.json", "checks-repeat.json")],
            disagreement=changes,
            outputs={p.name: sha(p) for p in files},
        ),
    )
    print("changes", changes)
    for v in summaries:
        if v["model"] == "S" and v["subset"] == "all" and v["run"] == "first":
            print(v)
    for v in aligned:
        if v["model"] == "S" and v["subset"] == "all" and v["run"] == "first":
            print(
                v["source"],
                v["audit"],
                v["n"],
                v["aligned"],
                v["opposite"],
                v["mean_D"],
                v["D_lo"],
                v["D_hi"],
            )


if __name__ == "__main__":
    main()
