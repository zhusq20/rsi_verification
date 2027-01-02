"""Independent partial credit arithmetic on every four-answer tie."""

from collections import Counter, defaultdict
from math import sqrt
from statistics import mean
from . import ROOT, BASE, obj, rows, sha, matches, prompt


def effect(rate, grade):
    mu = mean(rate)
    sd = sqrt(sum((r - mu) ** 2 for r in rate) / 3)
    return sum((r - mu) * z for r, z in zip(rate, grade, strict=True)) / (
        4 * (sd + 1e-6)
    )


def mark(rate, grade):
    value = effect(rate, grade)
    return Counter(
        active=int(len(set(rate)) > 1),
        joint_active=int(len(set(rate)) > 1 and len(set(grade)) > 1),
        aligned=int(value > 1e-11),
        opposite=int(value < -1e-11),
        D=value,
    )


def examine(vs):
    assert len(vs) == 4 and len(set(map(len, vs))) == 1
    n = len(vs[0])
    if not n:
        return [], 0, 0
    varying = sum(0 < g.count("P") < 4 for g in zip(*vs, strict=True))
    return [v.count("P") / n for v in vs], int(varying > 0), varying / n


def partial():
    base = ROOT / "partial-credit"
    part = ROOT / "partial-outputs"
    config = obj(base / "plan.json")
    assert config["roster"] == sha(base / "roster.csv")
    assert config["spec"] == sha(BASE / "protocol/PARTIAL_CREDIT_zh.md")
    summary = obj(base / "audit.json")
    assert summary["meta"] == sha(base / "plan.json")
    assert all(sha(base / f) == h for f, h in summary["outputs"].items())
    assert obj(part / "frozen.json")["design"] == sha(
        BASE / "protocol/PARTIAL_OUTPUTS_zh.md"
    )
    assert all(sha(part / f) == h for f, h in obj(part / "audit.json")["files"].items())
    tags = {prompt(r): r for r in rows(part / "tags.csv")}
    literal = {
        (r["model"], r["step"], *prompt(r)): r["literal"]
        for r in rows(part / "literal.csv")
    }
    assert len(tags) == 800 and len(literal) == 7647
    panels = ("extra", "small", "public")
    info = {r["program"]: r for r in rows(base / "roster.csv")}
    vs = []
    for name in ("checks", "checks-repeat"):
        path = base / (name + ".csv")
        meta = obj(path.with_suffix(".json"))
        assert meta["plan"] == summary["meta"] and meta["results"] == sha(path)
        values = {r["program"]: r for r in rows(path)}
        assert len(values) == 27798 and values.keys() == info.keys()
        counts = Counter()
        for h, z in values.items():
            for f in panels:
                assert z["id"] == info[h]["id"] and len(z[f]) == int(info[h][f])
                assert set(z[f]) <= set("PWRT")
                counts[f] += len(z[f])
        assert counts == config["tests_per_pass"] and sum(counts.values()) == 695398
        vs.append(values)
    a, b = vs
    for f in panels:
        x = [(p, q) for h, z in a.items() for p, q in zip(z[f], b[h][f], strict=True)]
        assert sum(p != q for p, q in x) == summary["disagreement"][f + "_status"]
        assert (
            sum((p == "P") != (q == "P") for p, q in x)
            == summary["disagreement"][f + "_binary"]
        )
    selected = []
    for study in ("AS", "RT", "WUM"):
        p = ROOT / "comparisons" / study
        assert sha(p / "selection.json") == config["refs"][study]["groups"]
        selected.extend(
            z for z in rows(p / "answers.csv") if z["kind"] == "tie_rejected"
        )
    assert {r["program"] for r in selected} == a.keys()
    assert len(selected) == 30588
    overall = defaultdict(Counter)
    aligned = defaultdict(Counter)
    out = defaultdict(Counter)
    names = dict(
        shown="0", alternative="1", public="P", ten="T", novel="N", unclassified="U"
    )
    for i in range(0, len(selected), 4):
        g = selected[i : i + 4]
        key = (g[0]["model"], g[0]["step"], *prompt(g[0]))
        model = key[0]
        assert [int(x["slot"]) for x in g] == [0, 1, 2, 3]
        assert all(
            (x["model"], x["step"], *prompt(x)) == key
            and x["shown"] == "1"
            and x["joint"] == "0"
            for x in g
        )
        tests = [a[r["program"]] for r in g]
        tag = tags[prompt(g[0])]
        lit = list(map(int, literal.pop(key)))
        rates = {}
        sep = []
        for p in panels:
            rates[p], ok, prob = examine([t[p] for t in tests])
            sep.append(ok)
            overall[model][p + "_separable"] += ok
            overall[model][p + "_single_active"] += prob
            overall[model][p + "_active"] += int(len(set(rates[p])) > 1)
        overall[model].update(
            n=1,
            any_input=int(any(sep)),
            any_fraction=int(any(len(set(v)) > 1 for v in rates.values())),
        )
        x, y = rates["extra"], rates["small"]
        if not y:
            continue
        d = mark(x, y)
        aligned[model].update(d)
        aligned[model]["n"] += 1
        if model != "S":
            continue

        def limited(f, keep, normalize=True):
            labels = tag[f]
            chosen = [i for i, t in enumerate(labels) if t in keep]
            denom = len(chosen) if normalize else len(labels)
            if not denom:
                return []
            return [sum(t[f][j] == "P" for j in chosen) / denom for t in tests]

        def add(label, r, z):
            if r and z:
                out[label].update(mark(r, z))
                out[label]["n"] += 1

        add("all", x, y)
        add("literal", x, lit)
        for label, code in names.items():
            add(label, x, limited("small", code, False))
        for label, chars in [("different_pair", "PTN"), ("different_all", "N")]:
            grade = limited("small", chars)
            add(label, x, grade)
            add(label + "_restricted", limited("extra", "PTN"), grade)
    assert not literal
    for rec in rows(base / "summary.csv"):
        if rec["run"] == "first" and rec["subset"] == "all":
            for name, num in overall[rec["model"]].items():
                matches(num, rec[name])
    for rec in rows(base / "alignment.csv"):
        if (
            rec["run"] == "first"
            and rec["subset"] == "all"
            and rec["source"] == "extra"
            and rec["audit"] == "small"
        ):
            for name, num in aligned[rec["model"]].items():
                matches(num, rec[name])
    for rec in rows(part / "summary.csv"):
        if (
            rec["model"] == "S"
            and rec["run"] == "first"
            and rec["subset"] == "all"
            and rec["metric"] in out
        ):
            c = out[rec["metric"]]
            for f, k in [
                ("n", "n"),
                ("active", "active"),
                ("positive", "aligned"),
                ("negative", "opposite"),
                ("D_sum", "D"),
            ]:
                matches(rec[f], c[k])
    matches(sum(out[k]["D"] for k in names), out["all"]["D"])
    s = overall["S"]
    assert (s["n"], s["any_input"], s["extra_separable"], s["extra_active"]) == (
        905,
        269,
        203,
        190,
    )
    assert (aligned["S"]["aligned"], aligned["S"]["opposite"]) == (125, 15)
    assert (out["novel"]["aligned"], out["novel"]["opposite"]) == (44, 7)
    return dict(
        programs=len(a),
        tests=sum(counts.values()),
        novel=out["novel"]["D"] / 905,
        aligned=dict(aligned["S"]),
    )
