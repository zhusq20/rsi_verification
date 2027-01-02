"""Match the available sources of information at each distinct visit."""

from collections import defaultdict
from . import BASE, ROOT, rows, obj, sha, total, prompt
from .resampling import DEST, event

FOLDER = ROOT / "missing"


def sizes(g):
    return len(g), len({prompt(r) for r in g}), len({r["id"] for r in g})


def check_size(g, r):
    assert sizes(g) == tuple(int(r[f]) for f in ("visits", "prompts", "tasks"))


def cohort(r, subset):
    if subset == "screened":
        return r["risk"] == "0"
    return subset == "all" or r[subset] == "1"


def current():
    x = obj(FOLDER / "current.json")
    assert sha(BASE / "protocol/MISSING_zh.md") == x["design"]
    for f, name in (
        ("bank", "full-bank/audit.csv"),
        ("cohort", "tracked/pilot/paths.csv"),
        ("partial", "partial-credit/audit.json"),
        ("events", "missing/current.csv"),
        ("summary", "missing/cross.csv"),
    ):
        assert sha(ROOT / name) == x[f]
    data = rows(FOLDER / "current.csv")
    old = {prompt(r): r for r in rows(ROOT / "full-bank/audit.csv")}
    start = {r["id"]: r for r in rows(ROOT / "tracked/pilot/paths.csv")}
    primary = {
        (r["model"], event(r)): r
        for r in rows(ROOT / "partial-credit/groups.csv")
        if r["model"] in "ASRT"
    }
    direction = {
        (r["model"], event(r)): r["aligned"]
        for r in rows(ROOT / "partial-credit/measurements.csv")
        if r["source"] == "extra" and r["audit"] == "small"
    }
    assert len(data) == len(primary)
    for r in data:
        k = r["model"], event(r)
        o = primary.pop(k)
        h = old.get(prompt(r), {})
        s = start[r["id"]]
        split = any(int(o[f + "_variable_cases"]) for f in ("public", "extra", "small"))
        assert int(r["split"]) == int(o["any_input"]) == split
        assert int(r["archive"]) == int(bool(h)) == int(o["covered"])
        assert int(r["pass_history"]) == int(h.get("intersection", 0))
        assert int(r["best_history"]) == int(h.get("best_intersection", 0))
        assert r["program"] == h.get("program", "")
        assert r["positive"] == direction.get(k, "")
        assert int(r["remaining"]) == int(not split and not int(r["pass_history"]))
        assert r["copied"] == s["confirmed"] and r["risk"] == s["risk"]
        assert int(r["no_good_history"]) == int(
            int(s["confirmed"]) and not int(s["intersection"])
        )
        assert int(r["literal"]) == int(o["direct"] == "4")
    assert not primary
    for z in rows(FOLDER / "cross.csv"):
        criteria = {
            "all": {},
            "split": {"split": "1"},
            "no_split": {"split": "0"},
            "split_history": {"split": "1", "pass_history": "1"},
            "no_split_history": {"split": "0", "pass_history": "1"},
            "split_missing": {"split": "1", "pass_history": "0"},
            "remaining": {"remaining": "1"},
        }
        wanted = criteria[z["category"]]
        g = [
            r
            for r in data
            if r["model"] == z["model"]
            and cohort(r, z["subset"])
            and all(r[f] == v for f, v in wanted.items())
        ]
        check_size(g, z)
        assert int(z["best"]) == total(g, "best_history")
        assert int(z["passing"]) == total(g, "pass_history")
        assert int(z["absent"]) == len(g) - total(g, "archive")
        assert int(z["failed"]) == total(g, "archive") - total(g, "pass_history")
        assert int(z["positive"]) == sum(r["positive"] == "1" for r in g)
    s = [r for r in data if r["model"] == "S"]
    gap = [r for r in s if int(r["remaining"])]
    assert sizes(gap) == (621, 274, 172) and not total(gap, "best_history")
    assert len(s) == 905 and total(s, "split") == 269 and total(s, "pass_history") == 28
    assert total(gap, "archive") == 71 and total(gap, "literal") == 331
    return {event(r): r for r in s}


def draws(part, visits):
    path = FOLDER / part
    meta = obj(path / "proof.json")
    assert meta["current"] == sha(FOLDER / "current.json")
    assert all(sha(path / f) == h for f, h in meta["files"].items())
    data = {}
    for source, files in meta["sources"].items():
        assert all(sha(DEST / source / f) == h for f, h in files.items())
        for r in rows(DEST / source / "observations.csv"):
            key = event(r)
            if r["mode"] == "archive":
                assert (r["program"], r["intersection"]) == (
                    visits[key]["program"],
                    visits[key]["pass_history"],
                )
                continue
            assert data.setdefault((key, r["mode"], r["stream"]), r) == r
    pairs = rows(path / "joined.csv")
    assert len(pairs) == len(data) == 905 * {"base": 2, "fresh": 9, "all": 18}[part]
    by_event = defaultdict(list)
    lookup = defaultdict(list)
    for r in pairs:
        k = event(r)
        original = data.pop((k, r["mode"], r["stream"]))
        assert all(r[f] == v for f, v in visits[k].items())
        for field in ("joint", "strict", "intersection", "all_checks", "any_small"):
            assert r[field] == original[field]
        assert int(r["new"]) == int(
            r["intersection"] == "1" and r["pass_history"] == "0"
        )
        assert int(r["new_best"]) == int(
            r["any_small"] == "1" and r["best_history"] == "0"
        )
        assert int(r["unsupported_new"]) == int(r["joint"]) - int(r["intersection"])
        by_event[k].append(r)
        lookup[r["mode"], r["stream"]].append(r)
        lookup[r["mode"], "combined"].append(r)
    assert not data and by_event.keys() == visits.keys()
    report = {}
    for r in rows(path / "summary.csv"):
        if r["subset"] != "all":
            continue
        condition = {
            "all": {},
            "remaining": {"remaining": "1"},
            "absent": {"archive": "0"},
            "no_split_history": {"split": "0", "pass_history": "1"},
            "split_missing": {"split": "1", "pass_history": "0"},
            "archive_fail": {"archive": "1", "pass_history": "0"},
        }[r["category"]]
        g = [
            z
            for z in lookup[r["mode"], r["stream"]]
            if all(z[f] == v for f, v in condition.items())
        ]
        assert len(g) == int(r["units"]) and 4 * len(g) == int(r["draws"])
        check_size(list({event(v): v for v in g}.values()), r)
        for f in (
            "joint",
            "intersection",
            "any_small",
            "all_checks",
            "new",
            "new_best",
            "unsupported_new",
            "strict",
        ):
            successes = [t for t in g if t[f] == "1"]
            assert len(successes) == int(r[f])
            assert len({event(z) for z in successes}) == int(r[f + "_visits"])
            assert len({z["id"] for z in successes}) == int(r[f + "_tasks"])
        if r["category"] == "remaining" and r["stream"] == "combined":
            report[r["mode"]] = [
                int(r[f])
                for f in ("joint", "intersection", "any_small", "any_small_visits")
            ]
    if part == "all":
        union = rows(path / "union.csv")
        assert len(union) == 905 and set(map(event, union)) == visits.keys()
        for r in union:
            k = event(r)
            assert all(r[f] == v for f, v in visits[k].items())
            found = any(int(t["any_small"]) for t in by_event[k])
            assert int(r["fresh_any"]) == int(found)
            assert int(r["new"]) == int(found and r["best_history"] == "0")
            assert int(r["missing_even_then"]) == int(
                not found and r["best_history"] == r["split"] == "0"
            )
        for r in rows(path / "bounds.csv"):
            g = [v for v in union if cohort(v, r["subset"])]
            assert len(g) == int(r["n"])
            check_size([v for v in g if int(v[r["metric"]])], r)
        report["remaining"] = sizes([v for v in union if int(v["missing_even_then"])])
    return report


def sources(parts=("base", "fresh")):
    visits = current()
    return {p: draws(p, visits) for p in parts}
