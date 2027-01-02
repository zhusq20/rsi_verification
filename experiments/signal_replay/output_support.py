"""Does the original test suite require outputs outside the displayed answer set?"""

import argparse
from collections import defaultdict
from statistics import mean

from codecontests_source import panels
from diagnostics import CONTRASTS, RESULTS, write_csv, table
from extended_checks import additional
from extended_report import effect, question_order
from upstream_cases import test_input
from selection import sha, save
from freeze import HERE

DEST = RESULTS / "outputs"
DESIGN = HERE / "protocol/OUTPUTS_zh.md"


def signature(x):
    fields = x.split()
    return (fields[0] if fields else "", len(fields), len(test_input(x)))


def predictions(examples, x):
    base = [(test_input(a), tuple(b.split())) for a, b in examples]
    if not base:
        return None, None
    for a, y in base:
        if test_input(x) == a:
            return y, y
    first, n, chars = signature(x)
    choose = next((y for a, y in base if signature(a)[0] == first), base[0][1])
    near = min(
        base,
        key=lambda p: (abs(signature(p[0])[1] - n), abs(signature(p[0])[2] - chars)),
    )[1]
    return choose, near


def coverage(examples, hidden):
    public = {tuple(y.split()) for _, y in examples}
    expected = {tuple(y.split()) for _, y in hidden}
    results = [
        (predictions(examples, x), tuple(y.split())) for x, y in examples + hidden
    ]
    return dict(
        outputs=len(expected),
        novel=len(expected - public),
        requires_new=int(bool(expected - public)),
        head=int(all(a == c for (a, b), c in results)),
        length=int(all(b == c for (a, b), c in results)),
    )


def scan():
    ext = additional()
    rows = []
    for k, (panel, q) in panels().items():
        if panel == "training":
            continue
        examples = q["examples"]
        tests = q["hidden"]
        original = coverage(examples, tests)
        added = ext[k]["generated"] + ext[k]["private"]
        expanded = coverage(examples, tests + added)
        rows.append(
            dict(
                panel=panel,
                id=k,
                public=len(examples),
                public_outputs=len({tuple(y.split()) for x, y in examples}),
                original_extra=len(tests),
                **original,
                expanded_extra=len(tests) + len(added),
                **{"expanded_" + k: v for k, v in expanded.items()},
            )
        )
    assert len(rows) == 470
    out = []
    for panel in ("original", "supplement"):
        rs = [r for r in rows if r["panel"] == panel]
        for suite, prefix in (("original", ""), ("expanded", "expanded_")):
            out.append(
                dict(
                    panel=panel,
                    suite=suite,
                    tasks=len(rs),
                    no_public=sum(not r["public"] for r in rs),
                    public_one=sum(r["public_outputs"] == 1 for r in rs),
                    covered=sum(not r[prefix + "requires_new"] for r in rs),
                    head=sum(r[prefix + "head"] for r in rs),
                    length=sum(r[prefix + "length"] for r in rs),
                    either=sum(r[prefix + "head"] or r[prefix + "length"] for r in rs),
                )
            )
    write_csv(DEST / "coverage.csv", rows, freeze=True)
    write_csv(DEST / "summary.csv", out, freeze=True)
    save(
        DEST / "check.json",
        dict(protocol=sha(DESIGN), coverage=sha(DEST / "coverage.csv")),
        freeze=True,
    )
    print(*out, sep="\n")
    print(next(r for r in rows if r["id"] == "test101"))


def report():
    questions = table(DEST / "coverage.csv")
    summaries = []
    contrasts = []
    for panel in ("original", "supplement"):
        records = table(RESULTS / f"development/{panel}/programs.csv")
        for label in ("known", "novel"):
            ids = {
                r["id"]
                for r in questions
                if r["panel"] == panel
                and r["requires_new"] == str(int(label == "novel"))
            }
            data = defaultdict(dict)
            for r in records:
                if r["id"] in ids:
                    data[r["model"]][r["id"], r["seed"]] = r
            if not data:
                continue
            for m, by in data.items():
                assert len(by) == len(ids) * (3 if m in "BD" else 1)
                summaries.append(
                    dict(
                        panel=panel,
                        stratum=label,
                        model=m,
                        tasks=len(ids),
                        n=len(by),
                        **{
                            k: sum(int(r[k]) for r in by.values())
                            for k in (
                                "original",
                                "wrong",
                                "timeout",
                                "runtime",
                                "constructed",
                                "expanded",
                                "intersection",
                            )
                        },
                    )
                )
            for a, b in [("D", "B"), *CONTRASTS]:
                assert set(data[a]) == set(data[b])
                paired = defaultdict(list)
                for k, r in data[a].items():
                    paired[k[0]].append(
                        int(r["original"]) - int(data[b][k]["original"])
                    )
                contrasts.append(
                    dict(
                        panel=panel,
                        stratum=label,
                        a=a,
                        b=b,
                        n=len(data[a]),
                        **effect(
                            [
                                mean(paired[k])
                                for k in question_order(
                                    paired, "early" if a == "D" else "pilot", panel
                                )
                            ]
                        ),
                    )
                )
    write_csv(DEST / "models.csv", summaries)
    write_csv(DEST / "contrasts.csv", contrasts)
    print(*[r for r in contrasts if r["a"] + r["b"] == "TR"], sep="\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["scan", "report"])
    args = p.parse_args()
    if args.action == "scan":
        scan()
    else:
        report()
