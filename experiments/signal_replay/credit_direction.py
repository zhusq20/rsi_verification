"""Redistribution of the response coefficients under a nested binary verifier."""

import argparse
from collections import defaultdict
from functools import lru_cache
from itertools import groupby
from math import fsum, isclose, sqrt
from statistics import mean, median

from diagnostics import RESULTS, table, write_csv
from comparison_flow import classify
from freeze import HERE, OUT, SEED
from selection import read, save, sha

ROOT = RESULTS / "coefficient"
DESIGN = HERE / "protocol/CREDIT_DIRECTION_zh.md"
KINDS = ("gained", "lost", "reordered")
FLOW = ("removed", "verified", "other_survivor", "relief")
NUMBERS = (
    "downgraded",
    "raised_verified",
    "raised_other",
    "spared",
    "split_survivors",
    "qualified",
)
MASKS = ("shown", "joint", "original", "tested")


def advantage(count, y):
    assert int(y) <= count <= 3 + int(y)
    return (int(y) - count / 4) / (sqrt(count * (4 - count) / 12) + 1e-6)


@lru_cache(maxsize=40)
def transfer(p, b, y):
    assert 0 <= y <= b <= p <= 4
    k = classify(p, b)
    plus = advantage(b, 1) - advantage(p, 1) if b else 0.0
    less = advantage(b, 0) - advantage(p, 0) if p < 4 else 0.0
    down = advantage(p, 1) - advantage(b, 0) if p > b else 0.0
    assert min(plus, less, down) >= 0
    assert bool(plus) == (k in ("gained", "reordered"))
    assert bool(down) == (k in KINDS)
    assert bool(less) == (k in ("lost", "reordered"))
    d = {
        "removed": (p - b) * down,
        "verified": y * plus,
        "other_survivor": (b - y) * plus,
        "relief": (4 - p) * less,
        "downgraded": (p - b) if down else 0,
        "raised_verified": y if plus else 0,
        "raised_other": (b - y) if plus else 0,
        "spared": (4 - p) if less else 0,
        "split_survivors": int(0 < y < b),
        "qualified": y,
    }
    assert isclose(
        d["removed"], d["verified"] + d["other_survivor"] + d["relief"], abs_tol=1e-12
    )
    return d


def grade(part):
    prefix = RESULTS / "comparisons"
    root = RESULTS / "train-small/comparisons"
    size = {r["id"]: int(r["small"]) for r in table(root / "inputs.csv")}
    public = {r["id"]: int(r["public"]) for r in table(prefix / "inputs.csv")}
    assert len(size) == len(public) == 400 and not size["train706"]
    values = []
    for p in (prefix, root):
        f = p / part / "checks.csv"
        assert sha(f) == read(f.with_suffix(".json"))["results"]
        values.append({q["program"]: q for q in table(f)})
    grades = {}
    for h, r in values[0].items():
        q = values[1][h]
        k = r["id"]
        assert q["id"] == k
        grade_original = int(r["extra"] == "P" * 10 and r["public"] == "P" * public[k])
        grade_full = grade_original * int(q["small"] == "P" * size[k])
        grades[h] = (grade_original, grade_full)
    return grades


def ledgers():
    risk = {
        r["id"]
        for r in table(RESULTS / "train-small/comparisons/inputs.csv")
        if int(r["flagged"])
    }
    assert len(risk) == 28
    refs = [
        RESULTS / "train-small/comparisons/inputs.csv",
        RESULTS / "comparisons/inputs.csv",
    ]
    out = []
    for selection in ("AS", "RT", "WUM"):
        p = RESULTS / "comparisons" / selection
        f = p / "answers.csv"
        assert read(p / "selection.json")["roster"] == sha(f)
        refs.extend(
            [
                f,
                p / "checks.csv",
                RESULTS / "train-small/comparisons" / selection / "checks.csv",
            ]
        )
        test = grade(selection)
        for (m, s, j), stream in groupby(
            table(f), lambda q: (q["model"], int(q["step"]), int(q["group"]))
        ):
            g = list(stream)
            assert len(g) == 4 and [int(r["slot"]) for r in g] == [0, 1, 2, 3]
            k, v = g[0]["id"], int(g[0]["show"])
            assert all((r["id"], int(r["show"])) == (k, v) for r in g)
            masks = {}
            for name in MASKS:
                if name in ("shown", "joint"):
                    mask = "".join(r[name] for r in g)
                else:
                    idx = int(name == "tested")
                    mask = "".join(
                        str(test[r["program"]][idx]) if r["joint"] == "1" else "0"
                        for r in g
                    )
                masks[name] = mask
            assert all(
                y <= o <= b <= a for a, b, o, y in zip(*masks.values(), strict=True)
            )
            kind = classify(masks["shown"].count("1"), masks["joint"].count("1"))
            assert all(r["kind"] == kind for r in g)
            out.append(
                dict(
                    model=m,
                    step=s,
                    group=j,
                    id=k,
                    show=v,
                    kind=kind,
                    risk=int(k in risk),
                    **masks,
                )
            )
    assert len(out) == 7 * 3200
    write_csv(ROOT / "masks.csv", out, freeze=True)
    save(
        ROOT / "inputs.json",
        dict(
            design=sha(DESIGN),
            files={str(q.relative_to(RESULTS)): sha(q) for q in refs},
            masks=sha(ROOT / "masks.csv"),
        ),
        freeze=True,
    )
    return out


def fraction(n, d):
    return 100 * n / d if d else ""


def result(rows):
    out = []
    for m in "ASRTWUM":
        own = [z for z in rows if z["model"] == m]
        for frame, field in (
            ("all", "tested"),
            ("original", "original"),
            ("screened", "tested"),
        ):
            groups = [t for t in own if frame != "screened" or not t["risk"]]
            assert len(groups) == (2976 if frame == "screened" else 3200)
            for kind in ("all", *KINDS, "same"):
                g = [t for t in groups if kind == "all" or t["kind"] == kind]
                a = [
                    transfer(*(t[f].count("1") for f in ("shown", "joint", field)))
                    for t in g
                ]
                rec = {f: fsum(t[f] for t in a) for f in FLOW}
                rec.update({f: sum(t[f] for t in a) for f in NUMBERS})
                for f in FLOW[1:]:
                    rec[f + "_pct"] = fraction(rec[f], rec["removed"])
                rec["verified_survivor_pct"] = fraction(
                    rec["verified"], rec["verified"] + rec["other_survivor"]
                )
                out.append(
                    dict(model=m, criterion=frame, kind=kind, groups=len(g), **rec)
                )
                if kind == "all" or (m == "S" and frame == "all"):
                    print(
                        m,
                        frame,
                        kind,
                        len(g),
                        *[round(rec[k], 2) for k in FLOW],
                        *(rec[k] for k in NUMBERS),
                        str(rec["verified_survivor_pct"])[:6],
                    )
    write_csv(ROOT / "summary.csv", out, freeze=True)
    save(
        ROOT / "analysis.json",
        dict(source=sha(ROOT / "inputs.json"), summary=sha(ROOT / "summary.csv")),
        freeze=True,
    )


def fork_measure(g):
    folder = OUT / "fork/score"
    state = read(folder / "summary.json")
    assert state["exact"] and len(state["steps"]) == 100
    target = {
        (r["step"], r["id"], r["show"]): r
        for r in g
        if r["model"] == "S" and r["kind"] in ("gained", "same", "reordered")
    }
    assert len(target) == 493
    records = []
    for i, h in enumerate(state["steps"], 301):
        file = folder / f"step-{i}.json"
        assert sha(file) == h
        z = read(file)
        for j, spec in enumerate(z["specs"]):
            if spec["kind"] not in ("gained", "same", "reordered"):
                continue
            q = target.pop((i, spec["id"], spec["show"]))
            assert q["kind"] == spec["kind"]
            for f in ("shown", "joint"):
                assert q[f] == "".join(map(str, spec[f]))
            for metric in ("tested", "original"):
                y = q[metric]
                pos = [a for a, v in enumerate(y) if v == "1"]
                neg = [a for a, v in enumerate(y) if v == "0" and spec["joint"][a]]
                if not pos or not neg:
                    continue
                for b, temp in enumerate((1, 0.75)):
                    r = {f: q[f] for f in ("id", "step", "show", "kind", "risk")}
                    r.update(
                        metric=metric, temperature=temp, valid=len(pos), other=len(neg)
                    )
                    for arm in ("before", "W", "U", "M", "S"):
                        arr = z["values"][arm][j]
                        good = mean(arr[a][b] for a in pos)
                        bad = mean(arr[a][b] for a in neg)
                        r[arm + "_valid"] = good
                        r[arm + "_other"] = bad
                        r[arm + "_gap"] = good - bad
                    for difference in (
                        "S-W",
                        "U-W",
                        "M-W",
                        "S-U",
                        "S-M",
                        "S-before",
                        "W-before",
                    ):
                        p, w = difference.split("-")
                        for f in ("valid", "other", "gap"):
                            r[difference + "_" + f] = r[p + "_" + f] - r[w + "_" + f]
                    records.append(r)
    assert not target
    write_csv(ROOT / "local.csv", records, freeze=True)
    report = []
    for criterion in ("all", "original", "screened"):
        for temp in (1, 0.75):
            items = [
                t
                for t in records
                if t["temperature"] == temp
                and t["metric"] == ("original" if criterion == "original" else "tested")
                and (criterion != "screened" or not t["risk"])
            ]
            for label in ("all", "changed", "gained", "reordered", "same"):
                subset = [
                    t
                    for t in items
                    if label == "all"
                    or t["kind"] == label
                    or (label == "changed" and t["kind"] != "same")
                ]
                if not subset:
                    continue
                for quantity in (k for k in records[0] if "-" in k):
                    batches = defaultdict(list)
                    for r in subset:
                        batches[r["step"]].append(r[quantity])
                    a = [mean(t) for t in batches.values()]
                    report.append(
                        dict(
                            criterion=criterion,
                            temperature=temp,
                            kind=label,
                            effect=quantity,
                            visits=len(subset),
                            questions=len({r["id"] for r in subset}),
                            steps=len(a),
                            avg=mean(a),
                            median=median(a),
                            positive=sum(t > 0 for t in a),
                            negative=sum(t < 0 for t in a),
                            per_visit=mean(r[quantity] for r in subset),
                        )
                    )
                    if criterion == "all" and temp == 1 and quantity == "S-W_gap":
                        print(report[-1])
    write_csv(ROOT / "local-summary.csv", report, freeze=True)
    save(
        ROOT / "local.json",
        dict(
            source=sha(ROOT / "analysis.json"),
            trajectory=sha(folder / "summary.json"),
            files={p: sha(ROOT / p) for p in ("local.csv", "local-summary.csv")},
        ),
        freeze=True,
    )


if __name__ == "__main__":
    assert SEED == 42
    a = argparse.ArgumentParser()
    a.add_argument("--fork", action="store_true")
    args = a.parse_args()
    data = ledgers()
    result(data)
    if args.fork:
        fork_measure(data)
