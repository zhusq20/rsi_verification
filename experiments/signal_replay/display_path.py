"""Support for the same two baseline answers under matched and crossed displays."""

from statistics import mean, median
from diagnostics import RESULTS, SCORES, table, write_csv
from selection import read, save, sha

ROOT = RESULTS / "scoring-step"
OUTPUT = ROOT / "display"
FIELDS = ("matched", "crossed", "difference")


def path():
    seal = read(ROOT / "verified.json")
    assert seal["exact"] and seal["results"]["visits"] == sha(ROOT / "visits.csv")
    behavior = table(SCORES / "behavior.csv")
    initial = {
        r["id"]: r for r in behavior if r["model"] == "A" and int(r["confirmed"])
    }
    final = {r["id"]: r for r in behavior if r["model"] == "S" and r["id"] in initial}
    assert set(initial) == set(final) and len(final) == 25
    points = {}
    for r in table(ROOT / "visits.csv"):
        if r["kind"] != "dev_copy":
            continue
        assert float(r["temp"]) == 1.0 and r["id"] in initial
        for m, i in (("before", int(r["step"]) - 1), ("S", int(r["step"]))):
            pt = points.setdefault((i, r["id"]), {})
            v = float(r[m])
            key = r["metric"]
            if key in pt:
                assert pt[key] == v
            pt[key] = v
    assert len(points) == 101 * 25
    report, grid = {}, []
    for (i, q), r in sorted(points.items()):
        matched, difference = r["own_pair"], r["display_match"]
        row = dict(
            step=i,
            id=q,
            retained=int(final[q]["confirmed"]),
            literal=int(initial[q]["literal"]),
            valid=int(final[q]["both_valid"]),
            matched=matched,
            crossed=matched - difference,
            difference=difference,
        )
        report[i, q] = row
        grid.append(row)
    return report, grid


def main():
    data, grid = path()
    items, summary = [], []
    for k in sorted({q for i, q in data}):
        base, last = data[300, k], data[400, k]
        row = {f: base[f] for f in ("id", "retained", "valid", "literal")}
        for f in FIELDS:
            row[f + "_300"] = base[f]
            row[f + "_400"] = last[f]
            row[f + "_change"] = last[f] - base[f]
        items.append(row)
    for name, fn in (
        ("all", lambda r: True),
        ("retained", lambda r: r["retained"]),
        ("lost", lambda r: not r["retained"]),
        ("lost_valid", lambda r: not r["retained"] and r["valid"]),
        ("initial_literal", lambda r: r["literal"]),
        ("initial_other", lambda r: not r["literal"]),
    ):
        cohort = [r for r in items if fn(r)]
        for f in FIELDS:
            delta = [r[f + "_change"] for r in cohort]
            summary.append(
                dict(
                    subset=name,
                    metric=f,
                    tasks=len(delta),
                    before=mean(r[f + "_300"] for r in cohort),
                    after=mean(r[f + "_400"] for r in cohort),
                    diff=mean(delta),
                    median=median(delta),
                    positive=sum(d > 0 for d in delta),
                    negative=sum(d < 0 for d in delta),
                )
            )
    fields = {}
    for name, items in (("path", grid), ("questions", items), ("summary", summary)):
        p = OUTPUT / (name + ".csv")
        write_csv(p, items, freeze=True)
        fields[name] = sha(p)
    save(
        OUTPUT / "identity.json",
        dict(
            scores=sha(ROOT / "verified.json"),
            panel=sha(SCORES / "behavior.csv"),
            tables=fields,
        ),
        freeze=True,
    )
    for r in summary:
        if r["metric"] == "difference" or r["subset"] == "all":
            print(
                r["subset"],
                r["metric"],
                r["tasks"],
                round(r["before"], 6),
                round(r["after"], 6),
                r["positive"],
                r["negative"],
            )


if __name__ == "__main__":
    main()
