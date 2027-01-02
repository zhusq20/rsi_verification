"""Check coverage, identity, size and outcomes for larger inputs without executing code."""

from collections import Counter
from . import BASE, ROOT, PILOT, rows, obj, sha, total
from .resampling import event, DEST as RESAMPLING

FOLDER = ROOT / "rare"


def audit():
    import hashlib
    import rare_inputs

    plan = obj(FOLDER / "plan.json")
    assert plan["plan"] == sha(BASE / "protocol/RARE_zh.md")
    assert plan["cases"] == sha(BASE / "rare_inputs.py")
    assert plan["added"] == sha(FOLDER / "new.csv")
    assert plan["original"] == sha(ROOT / "train-small/frozen.json")
    for study, h in plan["sources"].items():
        assert sha(ROOT / "missing" / study / "proof.json") == h
    meta = {(t["id"], t["name"]): t for t in rows(FOLDER / "new.csv")}
    assert len(meta) == 23 and not any(z["overlap"] for z in meta.values())
    cases = rare_inputs.cases()
    for k, tests in cases.items():
        for name, x, y in tests:
            for f, s in (("input", x), ("answer", y)):
                assert hashlib.sha256(s.encode()).hexdigest() == meta[k, name][f]
                assert len(s.encode()) == int(meta[k, name][f + "_bytes"])
            assert len(y.encode()) < 2**20
    ctl = obj(FOLDER / "control.json")
    assert ctl["plan"] == sha(FOLDER / "plan.json")
    assert all(sha(BASE / "scale_checks" / f) == h for f, h in ctl["controls"].items())
    assert len(ctl["checks"]) == 23 and all(
        r["outcomes"] == ["pass", "pass"] for r in ctl["checks"]
    )
    assert {(r["id"], r["name"]) for r in ctl["checks"]} == meta.keys()
    fr = obj(FOLDER / "frozen.json")
    assert fr["plan"] == ctl["plan"] and fr["answers"] == sha(FOLDER / "answers.csv")
    data = rows(FOLDER / "answers.csv")
    assert fr["draws"] == len(data) == 16
    assert fr["programs"] == len({r["program"] for r in data}) == 16
    for study in ("base", "fresh"):
        raw = PILOT / ("resample" if study == "base" else study)
        chosen = {
            (event(r), r.get("stream", "742000000")): r
            for r in rows(raw / "selection.csv")
        }
        selected = [r for r in data if r["family"] == study]
        needed = [
            r
            for r in rows(ROOT / "missing" / study / "joined.csv")
            if r["remaining"] == r["any_small"] == "1"
        ]
        original = {r["program"]: r for r in rows(raw / "judgments.csv")}
        small = obj(RESAMPLING / study / "small.json")
        expected = Counter()
        for z in needed:
            e = event(z)
            tags = chosen[e, z["stream"]][z["mode"] + "_candidates"].split()
            for i, h in enumerate(tags):
                if int(original[h]["strict"]) and set(small[h]) == {"P"}:
                    expected[e, z["stream"], z["mode"], h, int(i == 0)] += 1
        assert expected == Counter(
            (event(z), z["stream"], z["mode"], z["program"], int(z["first"]))
            for z in selected
        )
    subset = [z for z in data if z["family"] == "fresh"]
    assert (
        len(subset) == 15
        and len({event(z) for z in subset}) == 8
        and len({z["id"] for z in subset}) == 4
    )
    assert total(subset, "first") == 14
    first = {}
    for suffix in ("", "-repeat"):
        path = FOLDER / f"checks{suffix}.csv"
        record = obj(path.with_suffix(".json"))
        assert record["frozen"] == sha(FOLDER / "frozen.json") and record[
            "checks"
        ] == sha(path)
        checked = {r["program"]: r for r in rows(path)}
        assert checked.keys() == {r["program"] for r in data}
        assert (
            sum(
                len(r[f])
                for r in checked.values()
                for f in ("original", "small", "extended", "scale")
            )
            == record["executions"]
        )
        first = first or checked
        assert sorted(k for k in checked if first[k] != checked[k]) == record["changed"]
        for z in checked.values():
            assert len(z["scale"]) == len(cases[z["id"]])
            assert set(z["original"] + z["small"]) == {"P"}
            assert "T" in z["scale"] and len(z["extended"]) == 90
    by = Counter(r["id"] for r in subset)
    expanded = sum(set(first[r["program"]]["extended"]) == {"P"} for r in subset)
    assert expanded == 7
    return dict(
        visits=8,
        samples=by,
        expanded=expanded,
        larger_pass=0,
        controls=2 * len(meta),
        differences=len(record["changed"]),
    )
