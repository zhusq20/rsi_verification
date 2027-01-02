"""Reconstruct comparisons and probe scores from individual answer outcomes."""

from collections import Counter, defaultdict
from math import sqrt
from . import (
    BASE,
    ROOT,
    rows,
    obj,
    sha,
    matches,
    total,
    fixed_inputs,
    line_items,
    prompt,
    validated_csv,
)


def checks(root):
    paths = (root / "checks.csv", root / "checks-repeat.csv")
    for path in paths:
        assert obj(path.with_suffix(".json"))["results"] == sha(path)
    x, y = map(rows, paths)
    assert len(x) == len(y)
    for a, b in zip(x, y, strict=True):
        assert a.keys() == b.keys() and (a["id"], a["program"]) == (
            b["id"],
            b["program"],
        )
        for k in a.keys() - {"id", "program"}:
            assert (set(a[k]) == {"P"}) == (set(b[k]) == {"P"})
    return {r["program"]: r for r in x}


def ranking(r, z):
    n = sum(r)
    mean_r = n / 4
    sd = sqrt(sum((v - mean_r) ** 2 for v in r) / 3)
    value = sum((v - mean_r) * a for v, a in zip(r, z, strict=True)) / (4 * (sd + 1e-6))
    out = dict(
        active=int(n not in (0, 4)),
        score=value,
        aligned=int(value > 0),
        opposite=int(value < 0),
    )
    out["preferred_pass"] = (
        sum(x * y for x, y in zip(r, z, strict=True)) if out["active"] else 0
    )
    out["disfavored_pass"] = sum(z) - out["preferred_pass"] if out["active"] else 0
    return out


def comparisons():
    root = ROOT / "comparisons"
    small = ROOT / "train-small/comparisons"
    sizes = {a["id"]: int(a["small"]) for a in rows(small / "inputs.csv")}
    assert len(sizes) == 400 and sum(sizes.values()) == 5813
    assert {k for k, v in sizes.items() if not v} == {"train706"}
    seen = set()
    reported = {}
    raw = Counter()
    for family in ("AS", "RT", "WUM"):
        p = root / family
        h = small / family
        assert obj(p / "selection.json")["roster"] == sha(p / "answers.csv")
        assert obj(h / "selection.json")["source"] == sha(p / "selection.json")
        x = rows(p / "answers.csv")
        assert len(x) == 12800 * len(family)
        ten = checks(p)
        mini = checks(h)
        assert set(ten) == set(mini) == {r["program"] for r in x if r["program"]}
        for code in ten.keys() - seen:
            raw["standard"] += sum(len(ten[code][k]) for k in ("extra", "public"))
            raw["initial"] += len(ten[code]["constructed"])
            raw["extra"] += len(ten[code]["extra"])
            raw["public"] += len(ten[code]["public"])
            raw["small"] += len(mini[code]["small"])
        seen.update(ten)
        raw["answers"] += len(x)
        tests = {a: b for a, b in zip(("extra", "small"), (ten, mini), strict=True)}
        expected = {}
        for d, field in ((p, "extra"), (h, "small")):
            for r in rows(d / "groups.csv"):
                if r["audit"] == field:
                    expected[field, r["model"], r["step"], r["group"]] = r
        totals = Counter()
        for i in range(0, len(x), 4):
            g = x[i : i + 4]
            u = g[0]
            m, t, f = u["model"], u["id"], u["kind"]
            assert [v["slot"] for v in g] == list("0123") and all(
                prompt(v) == prompt(u) for v in g
            )
            s, b = [[int(v[k]) for v in g] for k in ("shown", "joint")]
            assert all(j <= i for i, j in zip(s, b, strict=True))
            a, c = sum(s), sum(b)
            label = (
                "zero_display"
                if a == 0
                else (
                    "tie_rejected" if c == 0 else "tie_accepted" if c == 4 else "gained"
                )
                if a == 4
                else "lost"
                if c == 0
                else "reordered"
                if c != a
                else "same"
            )
            assert label == f and all(v["kind"] == f for v in g)
            totals[m, f] += 1
            passed = {}
            for tag, count in (("extra", 10), ("small", sizes[t])):
                if not count:
                    continue
                table = tests[tag]
                z = [
                    int(bool(v["program"]) and table[v["program"]][tag] == "P" * count)
                    for v in g
                ]
                passed[tag] = z
                target = expected.pop((tag, m, u["step"], u["group"]))
                assert (
                    prompt(target) == prompt(u)
                    and target["kind"] == f
                    and total(g, "shown") == a
                )
                assert sum(z) == int(target["pass_count"])
                a0, a1 = ranking(s, z), ranking(b, z)
                for name, values in (("shown", a0), ("joint", a1)):
                    for k, v in values.items():
                        matches(v, target[name + "_" + k])
                gain = a1["score"] - a0["score"]
                matches(gain, target["delta"])
                for subset in (
                    ["all"] if int(target["flagged"]) else ["all", "screened"]
                ):
                    for k in ("all", f):
                        totals[m, tag, subset, k, "n"] += 1
                        totals[m, tag, subset, k, "gain"] += gain
            if m == "S" and "small" in passed:
                z = [
                    i * j for i, j in zip(passed["extra"], passed["small"], strict=True)
                ]
                totals[f, "holdout_total"] += sum(z)
                totals[f, "holdout_mixed"] += int(0 < sum(z) < 4)
                totals[f, "aligned"] += ranking(b, z)["aligned"]
                totals[f, "preferred_pass"] += sum(
                    x * y for x, y in zip(b, z, strict=True)
                )
        assert not expected
        for d, tag in ((p, "extra"), (h, "small")):
            for r in rows(d / "contrasts.csv"):
                if r["audit"] != tag:
                    continue
                m, f = r["model"], r["kind"]
                subset = "all" if r["subset"] == "all" else "screened"
                n = totals[m, tag, subset, "all", "n"]
                assert n == int(r["groups"])
                matches(totals[m, tag, subset, f, "gain"] / n, r["diff"])
                if f == subset == "all":
                    reported.setdefault(m, {})[tag] = round(float(r["diff"]), 6)
        if "S" in family:
            assert [
                totals["S", f]
                for f in ("gained", "lost", "reordered", "same", "tie_rejected")
            ] == [227, 519, 96, 170, 905]
            assert (
                totals["tie_rejected", "holdout_mixed"] == 0
                and totals["tie_rejected", "holdout_total"] == 16
            )
            assert (
                totals["gained", "aligned"] == 71
                and totals["lost", "holdout_total"] == 0
            )
            assert (
                totals["gained", "preferred_pass"]
                == totals["gained", "holdout_total"]
                == 140
            )
    assert len(seen) == 58663 and raw["answers"] == 89600
    assert raw["small"] == 192102
    assert raw["standard"] == 183210 and raw["initial"] == 45745
    assert raw["extra"] == 139501 and raw["public"] == 43709
    # Public and extra are counted once per program, excluding any additional early subset.
    return dict(programs=len(seen), **raw, alignment=reported)


def small_cases():
    grouped = []
    for label, folder, methods in [
        ("legal", ROOT / "legal/all", None),
        ("bank", ROOT / "full-bank", "bank_cases"),
        ("rest", ROOT / "train-small", "remaining_cases"),
    ]:
        meta = obj(folder / "frozen.json")
        counts = fixed_inputs(folder)
        ids = {r["id"] for r in rows(folder / "methods.csv")}
        if methods:
            for path, h in meta["modules"].items():
                assert sha(BASE / methods / path) == h
        grouped.append((label, ids, counts))
    sizes = {}
    for name, ids, counts in grouped:
        assert not ids.intersection(sizes)
        for k in ids:
            sizes[k] = counts[k]
    assert len(sizes) == 400 and sum(sizes.values()) == 5813
    assert [k for k in sizes if not sizes[k]] == ["train706"]
    p = ROOT / "full-bank"
    assert sha(p / "exhausted.jsonl") == obj(p / "frozen.json")["exhausted"]
    sizes["train706"] = len(line_items(p / "exhausted.jsonl"))
    assert sizes["train706"] == 8
    status = rows(p / "checks.csv")
    assert status == rows(p / "checks-repeat.csv")
    assert len(status) == 2541 and sum(len(r["statuses"]) for r in status) == 37090
    ch = {r["program"]: r for r in status}
    for r in status:
        assert len(r["statuses"]) == sizes[r["id"]]
    first = {prompt(r): r for r in rows(p / "first.csv")}
    bank = {prompt(r): r for r in rows(ROOT / "bank.csv")}
    assert len(first) == 420 and first.keys() == bank.keys()
    candidates = [
        r for r in rows(ROOT / "archive/candidates.csv") if r["trajectory"] == "A-42"
    ]
    assert {r["program"] for r in candidates} == ch.keys() and len(candidates) == 4662
    candidates.sort(key=lambda r: (int(r["step"]), int(r["slot"])))
    extracted = {}
    for r in candidates:
        extracted.setdefault(prompt(r), r["program"])
    for q, r in first.items():
        assert r["program"] == extracted[q] and r["strict"] == bank[q]["strict"]
        good = int(set(ch[r["program"]]["statuses"]) == {"P"})
        assert good == int(r["small"]) and int(r["intersection"]) == good * int(
            r["strict"]
        )
        assert int(r["public_small"]) == good * int(r["public"])
    assert total(first.values(), "public_small") == 284
    return sizes, first


def prompts(path, arms):
    f = validated_csv(path)
    second = validated_csv(path, "scores-repeat")
    assert len(f) == len(second) == 800 * len(arms)
    sizes, archive = small_cases()
    events = {prompt(r) for r in rows(ROOT / "fixed-A/events.csv") if int(r["covered"])}
    assert len(events) == 126
    data = defaultdict(dict)
    for r, z in zip(f, second, strict=True):
        m = r["model"]
        k = prompt(r)
        assert k not in data[m] and k == prompt(z) and r["program"] == z["program"]
        data[m][k] = r
        t = r["tests"]
        u = r["statuses"]
        assert len(t) == (0 if int(r["invalid"]) else int(r["n_public"]) + 10)
        assert len(u) == (0 if int(r["invalid"]) else sizes[k[0]])
        assert bool(r["program"]) != bool(int(r["invalid"]))
        assert int(r["strict"]) == int(set(t) == {"P"})
        assert int(r["extra10"]) == int(t[-10:] == "P" * 10)
        assert int(r["joint"]) == int(t[:2] == "PP")
        assert int(r["small"]) == int(set(u) == {"P"})
        assert int(r["intersection"]) == int(r["strict"]) * int(r["small"])
        assert r["stratum"] == (
            "requested"
            if k in events
            else "other_archived"
            if k in archive
            else "absent"
        )
        if k in archive:
            assert int(r["same_code"]) == int(r["program"] == archive[k]["program"])
        assert all(r[a] == z[a] for a in ("strict", "small", "intersection"))
    assert set(arms) == data.keys() and all(len(d) == 800 for d in data.values())
    return data


def probes():
    data = prompts(ROOT / "train-small/probe/ASRT", "ASRT")
    out = {}
    archive = small_cases()[1]
    for m, g in data.items():
        req = [r for r in g.values() if r["stratum"] == "requested"]
        out[m] = [
            total(g.values(), k)
            for k in ("joint", "strict", "intersection", "same_code")
        ]
        out[m].extend(
            [
                total(req, "intersection"),
                total(
                    (r for r in g.values() if r["stratum"] == "absent"), "intersection"
                ),
            ]
        )
        a, b = [
            [r for r in req if int(archive[prompt(r)]["public_small"]) == v]
            for v in (1, 0)
        ]
        assert (
            len(a) == 54
            and len(b) == 72
            and set(r["id"] for r in a).isdisjoint(r["id"] for r in b)
        )
        assert [total(ls, "intersection") for ls in (a, b)] == dict(
            A=[7, 0], S=[30, 0], R=[28, 1], T=[28, 0]
        )[m]
    assert [r[1] for r in out.values()] == [221, 256, 246, 250]
    return out
