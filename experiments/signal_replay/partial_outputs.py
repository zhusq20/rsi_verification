"""Which expected outputs contribute to agreement between two partial scores?"""

import argparse
from collections import defaultdict

import numpy as np

from diagnostics import RESULTS, table, write_csv
from freeze import HERE, original
from partial_credit import DEST, SMALL, series, frozen, library
from partial_report import labels, sets, direction
from selection import read, save, sha

ROOT = RESULTS / "partial-outputs"
DESIGN = HERE / "protocol/PARTIAL_OUTPUTS_zh.md"
PARTS = dict(
    shown="0", alternative="1", public="P", ten="T", novel="N", unclassified="U"
)


def codes(case, pair, show):
    first = tuple(pair[show][1].split())
    other = tuple(pair[1 - show][1].split())
    public = {tuple(y.split()) for _, y in case["public"]}
    generated = {tuple(y.split()) for _, y in case["extra"]}
    assert first != other

    def categorize(y):
        if not isinstance(y, str):
            return "U"
        s = tuple(y.split())
        if first == s:
            return "0"
        if other == s:
            return "1"
        if s in public:
            return "P"
        if s in generated:
            return "T"
        return "N"

    return {f: "".join(categorize(y) for _, y in case[f]) for f in ("extra", "small")}


def prepare(rows):
    from monitor import terminal

    cases, stamp = series()
    assert read(DEST / "plan.json")["source"] == stamp
    pool, _ = original()
    tags = []
    for k in sorted(pool):
        for j in (0, 1):
            tags.append(dict(id=k, show=j, **codes(cases[k], pool[k]["pair"], j)))
    write_csv(ROOT / "tags.csv", tags, freeze=True)
    source = library(rows)
    memo = {h: terminal(c) for h, (k, c) in source.items()}
    match = labels(rows)
    literals = []
    for i in range(0, len(rows), 4):
        g = rows[i : i + 4]
        m, s, k, v = [g[0][f] for f in ("model", "step", "id", "show")]
        y = pool[k]["pair"][int(v)][1].split()
        bits = "".join("1" if memo[r["program"]] == y else "0" for r in g)
        assert bits.count("1") == match[m, s, k, v]
        literals.append(dict(model=m, step=s, id=k, show=v, literal=bits))
    write_csv(ROOT / "literal.csv", literals, freeze=True)
    save(
        ROOT / "frozen.json",
        dict(
            design=sha(DESIGN),
            prior=sha(DEST / "plan.json"),
            literal=sha(ROOT / "literal.csv"),
            tags=sha(ROOT / "tags.csv"),
        ),
        freeze=True,
    )


def mask(v):
    return [i for i, x in enumerate(v) if x not in "01U"]


def counts(status, f, indices):
    return [sum(r[f][i] == "P" for i in indices) for r in status]


def compare(x, n, z, m):
    assert len(x) == len(z) == 4
    if not n or not m:
        return (0, 0, 0, 0, 0, 0.0)
    sign, value = direction(x, n, z, m)
    return (
        1,
        int(min(x) != max(x)),
        int(min(z) != max(z)),
        int(sign == 1),
        int(sign == -1),
        value,
    )


def decomposition(status, tag, literal):
    n = len(tag["extra"])
    m = len(tag["small"])
    assert n == 10 and all(
        len(z["extra"]) == n and len(z["small"]) == m for z in status
    )
    x = counts(status, "extra", range(n))
    y = counts(status, "small", range(m))
    idx = mask(tag["extra"])
    r = counts(status, "extra", idx)
    lm = list(map(int, literal))
    out = []

    def add(f, p, a, b, c, d, quantity):
        eligible, active, spread, pos, neg, z = compare(a, b, c, d)
        out.append(
            dict(
                metric=f,
                nonempty=int(p),
                items=quantity,
                eligible=eligible,
                active=active,
                audit_variable=spread,
                positive=pos,
                negative=neg,
                D=z,
            )
        )

    add("all", bool(m), x, n, y, m, m)
    for key, code in PARTS.items():
        keep = [j for j, t in enumerate(tag["small"]) if t == code]
        z = counts(status, "small", keep)
        add(key, bool(keep), x, n, z, m, len(keep))
    assert abs(out[0]["D"] - sum(t["D"] for t in out[1:])) < 1e-12
    for f, indices in (
        ("different_pair", mask(tag["small"])),
        ("different_all", [i for i, t in enumerate(tag["small"]) if t == "N"]),
    ):
        z = counts(status, "small", indices)
        q = len(indices)
        add(f, q > 0, x, n, z, q, q)
        add(f + "_same_subset", q > 0, x, n if q else 0, y, m, m)
        add(f + "_restricted", q * len(idx) > 0, r, len(idx), z, q, q)
        add(f + "_matched", q * len(idx) > 0, x, n if idx else 0, z, q, q)
    add("literal", True, x, n, lm, 1, 4)
    return out


def one(rows, checks, tags, literals, flags):
    for i in range(0, len(rows), 4):
        g = rows[i : i + 4]
        m, s, k, j = [g[0][f] for f in ("model", "step", "id", "show")]
        bit = literals[m, s, k, j]
        group = [checks[r["program"]] for r in g]
        assert all(x["id"] == k for x in group)
        for r in decomposition(group, tags[k, j], bit):
            yield dict(
                model=m,
                step=s,
                id=k,
                show=j,
                flag=int(k in flags),
                direct=bit.count("1"),
                **r,
            )


def group_summary(by, model, run, subset, ci):
    fields = sorted(by)
    ids = sorted({r["id"] for r in by["all"]})
    idx = {k: i for i, k in enumerate(ids)}
    # A category contributes zero when absent. Separately normalized readings
    # are missing without inputs. Each denominator is reported explicitly.
    x = np.zeros((len(ids), len(fields), 3), dtype=float)
    out = []
    for j, k in enumerate(fields):
        rows = by[k]
        inc = [r for r in rows if r["eligible"]]
        counts = {
            f: sum(r[f] for r in inc)
            for f in (
                "nonempty",
                "items",
                "active",
                "audit_variable",
                "positive",
                "negative",
            )
        }
        total = sum(r["D"] for r in inc)
        den = counts["nonempty"]
        rec = dict(
            model=model,
            run=run,
            subset=subset,
            metric=k,
            total=len(rows),
            n=len(inc),
            tasks=len({r["id"] for r in inc}),
            **counts,
            D_sum=total,
            mean=total / len(inc) if inc else "",
            per_nonempty=total / den if den else "",
            lo="",
            hi="",
            nonempty_lo="",
            nonempty_hi="",
        )
        for r in inc:
            x[idx[r["id"]], j] += (r["D"], 1, r["nonempty"])
        out.append(rec)
    if ci:
        n = len(ids)
        weights = (
            np.random.default_rng(42200)
            .multinomial(n, [1 / n] * n, 20000)
            .astype(float)
        )
        b = (weights @ x.reshape(n, -1)).reshape(len(weights), len(fields), 3)
        for i, r in enumerate(out):
            for index, p in ((1, ""), (2, "nonempty_")):
                good = b[:, i, index] > 0
                if good.all():
                    r[p + "lo"], r[p + "hi"] = np.percentile(
                        b[:, i, 0] / b[:, i, index], [2.5, 97.5]
                    )
    return out


def anomalies(rows, labels, tables):
    checks, again = tables["first"], tables["repeat"]
    out = []
    for i in range(0, len(rows), 4):
        g = rows[i : i + 4]
        m, s, k, j = [g[0][f] for f in ("model", "step", "id", "show")]
        if m != "S" or labels[m, s, k, j] != "1111":
            continue
        h = [r["program"] for r in g]
        for f in ("extra", "small", "public"):
            status = [checks[t][f] for t in h]
            for n, flags in enumerate(zip(*status, strict=True)):
                if "P" in flags and len(set(flags)) > 1:
                    repeat = "".join(again[t][f][n] for t in h)
                    out.append(
                        dict(
                            model=m,
                            step=s,
                            id=k,
                            show=j,
                            source=f,
                            index=n + 1,
                            statuses="".join(flags),
                            repeat=repeat,
                            programs=" ".join(h),
                        )
                    )
                    break
    return out


def run():
    rows, _ = frozen()
    record = read(ROOT / "frozen.json")
    assert record["design"] == sha(DESIGN) and record["prior"] == sha(
        DEST / "plan.json"
    )
    for f in ("literal", "tags"):
        assert sha(ROOT / (f + ".csv")) == record[f]
    tags = {(z["id"], z["show"]): z for z in table(ROOT / "tags.csv")}
    literals = {
        (z["model"], z["step"], z["id"], z["show"]): z["literal"]
        for z in table(ROOT / "literal.csv")
    }
    flags = {r["id"] for r in table(SMALL / "inputs.csv") if int(r["flagged"])}
    grade, _ = sets()
    ref = {
        (r["model"], r["step"], r["id"], r["show"]): float(r["D"])
        for r in table(DEST / "measurements.csv")
        if r["source"] == "extra" and r["audit"] == "small"
    }
    summary = []
    for run in ("first", "both"):
        entries = list(one(rows, grade[run], tags, literals, flags))
        if run == "first":
            for r in entries:
                if r["metric"] == "all" and r["eligible"]:
                    assert (
                        abs(r["D"] - ref[r["model"], r["step"], r["id"], r["show"]])
                        < 1e-10
                    )
            write_csv(ROOT / "contributions.csv", entries, freeze=True)
        by = defaultdict(lambda: defaultdict(list))
        for r in entries:
            by[r["model"], "all"][r["metric"]].append(r)
            if not r["flag"]:
                by[r["model"], "screened"][r["metric"]].append(r)
        for (m, subset), part in by.items():
            summary.extend(
                group_summary(part, m, run, subset, m == "S" and run == "first")
            )
    odd = anomalies(rows, literals, grade)
    write_csv(ROOT / "anomalies.csv", odd, freeze=True)
    write_csv(ROOT / "summary.csv", summary, freeze=True)
    save(
        ROOT / "audit.json",
        dict(
            source=sha(ROOT / "frozen.json"),
            prior=sha(DEST / "audit.json"),
            files={
                f: sha(ROOT / f)
                for f in ("summary.csv", "anomalies.csv", "contributions.csv")
            },
        ),
        freeze=True,
    )
    for r in summary:
        if r["model"] == "S" and r["run"] == "first" and r["subset"] == "all":
            print(
                *(
                    r[f]
                    for f in (
                        "metric",
                        "n",
                        "nonempty",
                        "positive",
                        "negative",
                        "mean",
                        "lo",
                        "hi",
                    )
                )
            )
    print(
        "anomalies", [(r["id"], r["source"], r["statuses"], r["repeat"]) for r in odd]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "report"))
    args = p.parse_args()
    if args.action == "prepare":
        prepare(frozen()[0])
    else:
        run()
