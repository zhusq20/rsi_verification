"""Verify the frozen scale audit using the task-level and case-level tables."""

from collections import Counter, defaultdict
import hashlib
from . import BASE, ROOT, obj, sha, rows, prompt, total, validated_csv

DIR = ROOT / "recovery-scale"
PAST = ROOT / "tracked/history"
PRE = ("1-100", "101-200", "201-300")
POLICIES = "AWUMSRT"
TIMES = (*PRE, *POLICIES, "first", *("greedy_" + m for m in POLICIES), "1-200", "1-300")
MEASURES = ("prior", "passed", "both", "narrow", "expanded", "full", "both_full")


def original_frame():
    plan = obj(DIR / "frame.json")
    cohort = ROOT / "tracked/pilot/paths.csv"
    assert (
        sha(cohort) == plan["cohort"]
        and sha(BASE / "protocol/RECOVERY_SCALE_zh.md") == plan["design"]
    )
    assert (
        sha(PAST / "checked.json") == plan["source"]
        and sha(PAST / "selected.csv") == plan["history"]
    )
    assert (
        sha(ROOT / "full-bank/first.csv") == plan["first"]
        and sha(DIR / "selected.csv") == plan["selected"]
    )
    frame = {r["id"] for r in rows(cohort) if int(r["confirmed"])}
    assert len(frame) == 138
    correct = {
        r["program"]
        for r in rows(PAST / "scores.csv")
        if r["id"] in frame and int(r["intersection"])
    }
    ledger = set()

    def new(r, where, step):
        key = where, str(step), r["id"], r["show"], r.get("slot", ""), r["program"]
        assert key not in ledger
        ledger.add(key)

    for r in rows(PAST / "selected.csv"):
        if not r["period"].startswith("greedy") and r["program"] in correct:
            new(r, r["period"], r["step"])
    for panel in ("ASRT", "WUM"):
        source = ROOT / "train-small/probe" / panel
        assert plan["greedy"][panel] == sha(source / "scores.csv")
        for r in validated_csv(source):
            if r["id"] in frame and int(r["intersection"]):
                new(r, "greedy_" + r["model"], 300 if r["model"] == "A" else 400)
    bank = set()
    for r in rows(ROOT / "full-bank/first.csv"):
        if r["id"] in frame and int(r["intersection"]):
            bank.add(r["id"])
            new(r, "first", r["step"])
    assert len(bank) == 13
    data = rows(DIR / "selected.csv")
    assert len(data) == len(ledger) == 1340 and len(correct) == 754
    for r in data:
        ledger.remove(
            tuple(r[f] for f in ("period", "step", "id", "show", "slot", "program"))
        )
        assert int(r["passing_archive"]) == (r["id"] in bank)
    assert not ledger and Counter(r["period"] for r in data) == plan["counts"]
    assert plan["queries"] == sorted({r["id"] for r in data})
    return frame, bank, data


def cases(generate=False):
    record = obj(DIR / "audit-plan.json")
    assert record["frame"] == sha(DIR / "frame.json")
    assert record["checks"] == sha(DIR / "inputs.csv") and record["controls"] == sha(
        DIR / "control.csv"
    )
    assert all(sha(BASE / f) == h for f, h in record["scripts"].items())
    candidates = rows(DIR / "inputs.csv")
    ids = {(r["id"], r["name"]): r for r in candidates}
    assert len(ids) == len(candidates) == 388
    controls = {(q, k, i) for q, k in ids for i in ("0", "1")}
    for r in rows(DIR / "control.csv"):
        controls.remove((r["id"], r["name"], r["repeat"]))
        assert r["result"] == "pass"
    assert not controls
    if generate:
        # A separate opt-in allows readers to reproduce every constructed
        # input and expected output. No model or sandboxed source is needed.
        from recovery_cases import proposed

        generated = proposed()
        pending = set(ids)
        for q, v in generated.items():
            for k, x, y in v:
                pending.remove((q, k))
                r = ids[q, k]
                for f, s in (("input", x), ("answer", y)):
                    assert hashlib.sha256(s.encode()).hexdigest() == r[f] and len(
                        s.encode()
                    ) == int(r[f + "_bytes"])
        assert not pending
    by = defaultdict(list)
    unique = set()
    for r in candidates:
        q = r["id"]
        assert (q, r["input"]) not in unique and int(r["answer_bytes"]) < 2**20
        unique.add((q, r["input"]))
        if not r["overlap"]:
            by[q].append(r)
    assert {k: len(v) for k, v in by.items()} == record["counts"]
    assert len(by) == 21 and sum(map(len, by.values())) == 330
    return by


def grades(data):
    by = cases()
    checked = obj(DIR / "verified.json")
    assert sha(DIR / "audit-plan.json") == checked["plan"]
    assert sha(PAST / "upstream.csv") == checked["source"]
    assert all(sha(DIR / (k + ".csv")) == v for k, v in checked["outputs"].items())
    valid = {r["program"]: r["id"] for r in data}
    assert len(valid) == 761
    extra = {
        r["program"]: int(r["expanded"])
        for r in rows(PAST / "upstream.csv")
        if r["program"] in valid
    }
    assert len(extra) == 754
    runs = []
    calls = []
    for suffix in ("", "-repeat"):
        g = {r["program"]: r for r in rows(DIR / f"checks{suffix}.csv")}
        new = list(rows(DIR / f"upstream{suffix}.csv"))
        assert len(new) == 7 and {r["program"] for r in new} == set(valid) - set(extra)
        assert g.keys() == valid.keys()
        ext = dict(extra)
        ext.update({r["program"]: int(set(r["statuses"]) <= {"P"}) for r in new})
        assert all(r["id"] == valid[r["program"]] for r in new)
        count = 0
        for h, r in g.items():
            k = valid[h]
            assert r["id"] == k and set(r["statuses"]) <= set("PWRT")
            assert len(r["statuses"]) == len(by[k])
            count += len(r["statuses"])
        assert count == 13449
        calls.append(count + sum(len(r["statuses"]) for r in new))
        runs.append((g, ext))
    assert checked["calls"] == calls
    marks = {}
    program_results = defaultdict(list)
    for r in rows(DIR / "grades.csv"):
        k, h = r["id"], r["program"]
        assert valid[h] == k and h not in marks
        a, b = [t[h]["statuses"] for t, f in runs]
        e, f = [v[h] for t, v in runs]
        assert a == r["first"] and b == r["second"] and len(a) == int(r["runs"])
        narrow = all(
            s == "P" or int(t["ambiguous_bound"]) for s, t in zip(a, by[k], strict=True)
        )
        left, right = all(s == "P" for s in a), all(s == "P" for s in b)
        values = dict(
            passed=left,
            both=left and right,
            narrow=narrow,
            expanded=e,
            expanded_repeat=f,
            full=left and e,
            both_full=left and right and e and f,
            changed=a != b,
            wrong="W" in a,
            timeout="T" in a,
            runtime="R" in a,
        )
        for j, v in values.items():
            assert int(r[j]) == v
        marks[h] = dict(prior=1, **values)
        program_results[k].append(r)
    assert len(marks) == len(valid)
    assert sum(t["changed"] for t in marks.values()) == checked["changes"]
    for r in rows(DIR / "reasons.csv"):
        group = program_results[r["id"]]
        assert int(r["programs"]) == len(group) and int(r["tests"]) == len(by[r["id"]])
        for f in (
            "passed",
            "both",
            "narrow",
            "expanded",
            "full",
            "wrong",
            "runtime",
            "timeout",
            "changed",
        ):
            assert total(group, f) == int(r[f])
        for f in "WRT":
            assert sum(set(q["first"]) - {"P"} == {f} for q in group) == int(
                r["only_" + f]
            )
    outcomes = {(r["id"], r["name"]): r for r in rows(DIR / "inputs-results.csv")}
    for k, group in program_results.items():
        for i, t in enumerate(by[k]):
            r = outcomes.pop((k, t["name"]))
            assert int(r["programs"]) == len(group)
            assert all(
                sum(q["first"][i] == f for q in group) == int(r[f]) for f in "PWRT"
            )
            assert sum(q["first"][i] != q["second"][i] for q in group) == int(
                r["changed"]
            )
    assert not outcomes
    return marks


def audit():
    report = obj(DIR / "report.json")
    assert sha(DIR / "verified.json") == report["grade"]
    assert all(sha(DIR / (p + ".csv")) == v for p, v in report["outputs"].items())
    tasks, bank, data = original_frame()
    outcomes = grades(data)
    passed = defaultdict(list)
    for r in data:
        t = r["period"]
        times = [t]
        if t in PRE:
            times.append("1-300")
            if t in PRE[:2]:
                times.append("1-200")
        for f in MEASURES:
            if outcomes[r["program"]][f]:
                for p in times:
                    passed[f, p].append(r)
    counts = {
        (f, t): Counter(q for q, j in {prompt(v) for v in passed[f, t]})
        for f in MEASURES
        for t in TIMES
    }
    seen = set()
    for r in rows(DIR / "prompts.csv"):
        f, q = r["metric"], r["id"]
        assert int(r["stored"]) == (q in bank)
        assert all(int(r[p]) == counts[f, p][q] for p in TIMES)
        seen.add((q, f))
    assert seen == {(q, f) for q in tasks for f in MEASURES}
    check = set()
    for r in rows(DIR / "summary.csv"):
        f, t, g = (r[k] for k in ("metric", "period", "group"))
        early = set(counts[f, "first"])
        group = {
            "all": tasks,
            "original_archive": bank,
            "original_other": tasks - bank,
            "matched": early,
            "unmatched": tasks - early,
        }[g]
        chosen = [v for v in passed[f, t] if v["id"] in group]
        multiplicity = (
            2
            if t == "first" or t.startswith("greedy")
            else 96
            if t == "1-300"
            else 64
            if t == "1-200"
            else 32
        )
        expected = dict(
            tasks=len(group),
            opportunities=multiplicity * len(group),
            passes=len(chosen),
            questions=len({x["id"] for x in chosen}),
            prompts=len({prompt(x) for x in chosen}),
            both=sum(counts[f, t][q] == 2 for q in group),
            programs=len({x["program"] for x in chosen}),
        )
        assert all(int(r[x]) == v for x, v in expected.items())
        check.add((f, g, t))
    assert len(check) == len(TIMES) * len(MEASURES) * 5
    result = {}
    check = set()
    for r in rows(DIR / "coverage.csv"):
        f, n = r["metric"], int(r["required"])
        check.add((f, n))
        hits = {t: {q for q, k in counts[f, t].items() if k >= n} for t in TIMES}
        points = {m: hits["greedy_" + m] for m in POLICIES}
        for m, s in points.items():
            assert int(r[m]) == len(s)
        s, a, b = (points[m] for m in "SRT")
        union = s | a | b
        expected = dict(
            stored=hits["first"],
            recent=hits["201-300"],
            past=hits["1-300"],
            union=union,
            common=s & a & b,
            S_only=s - (a | b),
            R_only=a - b,
            T_only=b - a,
            replay_only=(a | b) - s,
            outside_stored=union - hits["first"],
            outside_recent=union - hits["201-300"],
            outside_past=union - hits["1-300"],
        )
        assert all(int(r[x]) == len(v) for x, v in expected.items())
        if n == 1:
            result[f] = [
                int(r[k]) for k in ("stored", "past", "S", "R", "T", "outside_stored")
            ]
    assert check == {(f, n) for f in MEASURES for n in (1, 2)}
    assert result["prior"] == [13, 18, 11, 9, 9, 0]
    return result
