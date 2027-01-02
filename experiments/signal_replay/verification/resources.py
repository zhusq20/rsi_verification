"""Reconstruct all budget-specific outcomes from raw status codes and prior identities."""

from collections import Counter, defaultdict
from . import BASE, obj, rows, sha
from .recovery import DIR


def audit():
    root = DIR / "budget"
    plan = obj(root / "plan.json")
    assert plan["source"] == sha(DIR / "verified.json")
    assert plan["design"] == sha(BASE / "protocol/RESOURCE_zh.md")
    assert plan["limits"] == {"baseline": [2, 4, 512], "larger": [8, 16, 2048]}
    assert all(sha(BASE / f) == h for f, h in plan["scripts"].items())
    assert sha(root / "roster.csv") == plan["roster"]
    source = [
        r
        for r in rows(DIR / "selected.csv")
        if r["period"] == "first" or r["period"].startswith("greedy_")
    ]
    assert len(source) == 90 and source == rows(root / "roster.csv")
    identity = {r["program"]: r["id"] for r in source}
    assert len(identity) == 63
    inputs = defaultdict(list)
    for v in rows(DIR / "inputs.csv"):
        if not v["overlap"]:
            inputs[v["id"]].append(v["ambiguous_bound"] == "0")
    assert sum(map(lambda k: len(inputs[k]), identity.values())) == 1204
    freeze = obj(root / "complete.json")
    assert freeze["plan"] == sha(root / "plan.json")
    assert len(freeze["outputs"]) == 5
    assert all(sha(root / f) == h for f, h in freeze["outputs"].items())
    for b in ("baseline", "larger"):
        tests = rows(root / f"{b}-controls.csv")
        assert len(tests) == 13 and {r["id"] for r in tests} == set(identity.values())
        assert sum(len(r["status"]) for r in tests) == 277
        assert all(r["status"] == "P" * len(inputs[r["id"]]) for r in tests)
    original = {
        r["program"]: r["first"]
        for r in rows(DIR / "grades.csv")
        if r["program"] in identity
    }
    sets = {"main": original}
    for name, f in [
        ("baseline", "baseline-checks"),
        ("large", "larger-checks"),
        ("repeat", "larger-repeat"),
    ]:
        check = rows(root / (f + ".csv"))
        assert len(check) == 63 and {r["program"]: r["id"] for r in check} == identity
        sets[name] = {r["program"]: r["status"] for r in check}
    outcomes = {}
    for key, data in sets.items():
        assert all(
            len(s) == len(inputs[identity[h]]) and set(s) <= set("PWTRMDVOIKZLYA")
            for h, s in data.items()
        )
        outcomes[key, "full"] = {h for h, x in data.items() if set(x) == {"P"}}
        outcomes[key, "narrow"] = {
            h
            for h, x in data.items()
            if {a for a, b in zip(x, inputs[identity[h]], strict=True) if b} == {"P"}
        }
    for t in ("full", "narrow"):
        outcomes["stable", t] = outcomes["large", t] & outcomes["repeat", t]
    report = obj(root / "resources.json")
    assert (
        sha(root / "complete.json") == report["source"]
        and sha(root / "summary.csv") == report["summary"]
    )
    transitions = set()
    result = {}
    combinations = set()
    for r in rows(root / "summary.csv"):
        p, t, n = r["phase"], r["criterion"], int(r["required"])
        assert n in (1, 2)
        combinations.add((p, t, n))
        current = outcomes[p, t]
        base = outcomes["main", t]
        assert (len(current), len(current - base), len(base - current)) == tuple(
            int(r[f]) for f in ("programs", "gain", "loss")
        )
        for h in base ^ current:
            transitions.add((p, t, h, identity[h], int(h in base), int(h in current)))
        frame = defaultdict(lambda: defaultdict(set))
        for v in source:
            if v["program"] in current:
                frame[v["period"].removeprefix("greedy_")][v["id"]].add(v["show"])
        groups = {
            m: {k for k, g in frame[m].items() if len(g) >= n}
            for m in ["first", *"AWUMSRT"]
        }
        assert all(len(g) == int(r[k]) for k, g in groups.items())
        joint = groups["S"] | groups["R"] | groups["T"]
        assert len(joint) == int(r["union"]) and len(joint - groups["first"]) == int(
            r["outside"]
        )
        if n == 1:
            result[p + "-" + t] = [
                int(r[v]) for v in ["first", "S", "R", "T", "union", "outside"]
            ]
    assert len(combinations) == len(rows(root / "summary.csv")) == 20
    assert len(report["transitions"]) == len(transitions)
    for r in report["transitions"]:
        transitions.remove(
            tuple(
                r[f] for f in ("phase", "criterion", "program", "id", "previous", "now")
            )
        )
    assert not transitions
    result["exceptions"] = dict(Counter("".join(sets["baseline"].values())))
    return result
