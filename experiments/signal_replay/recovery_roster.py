"""Freeze the retrospective stress-test frame using outcome tables alone."""

from collections import Counter, defaultdict
from diagnostics import RESULTS, table, write_csv
from freeze import HERE
from selection import sha, read, save

DEST = RESULTS / "recovery-scale"
BASE = RESULTS / "tracked/history"
PILOT = RESULTS / "tracked/pilot/paths.csv"
DESIGN = HERE / "protocol/RECOVERY_SCALE_zh.md"
GREEDY = RESULTS / "train-small/probe"
ARCHIVE = RESULTS / "full-bank/first.csv"
PRE = ("1-100", "101-200", "201-300")
LATE = "AWUMSRT"
PERIODS = (*PRE, *LATE, "first", *("greedy_" + v for v in LATE))


def roster():
    meta = read(BASE / "checked.json")
    assert all(sha(BASE / f) == v for f, v in meta["files"].items())
    assert sha(BASE / "selected.csv") == read(BASE / "audit-plan.json")["selected"]
    frame = {
        r["id"]: int(r["intersection"]) > 0 for r in table(PILOT) if int(r["confirmed"])
    }
    assert len(frame) == 138 and sum(frame.values()) == 13
    grades = {
        r["program"]: r
        for r in table(BASE / "scores.csv")
        if int(r["intersection"]) and r["id"] in frame
    }
    assert len(grades) == 754
    refs = {}

    def add(t, r):
        k = r["id"]
        h = r["program"]
        assert len(h) == 64
        if h in grades:
            assert grades[h]["id"] == k
        y = (
            t,
            int(r.get("step", 300 if t == "greedy_A" else 400)),
            k,
            int(r["show"]),
            r.get("slot", ""),
        )
        assert y not in refs
        refs[y] = h

    for r in table(BASE / "selected.csv"):
        if r["program"] in grades and not r["period"].startswith("greedy_"):
            add(r["period"], r)
    for r in table(ARCHIVE):
        if r["id"] in frame and int(r["intersection"]):
            assert r["program"] in grades and frame[r["id"]]
            add("first", r)
    for m in ("ASRT", "WUM"):
        src = GREEDY / m / "scores.csv"
        assert sha(src) == read(src.with_suffix(".json"))["file"]
        for r in table(src):
            if r["id"] in frame and int(r["intersection"]):
                if m == "ASRT":
                    assert r["program"] in grades
                add("greedy_" + r["model"], r)
    assert len({k for _, _, k, _, _ in refs}) == 21 and len(set(refs.values())) == 761
    sources = []
    for (t, i, k, v, j), h in sorted(refs.items()):
        sources.append(
            dict(
                period=t,
                step=i,
                id=k,
                show=v,
                slot=j,
                program=h,
                passing_archive=int(frame[k]),
            )
        )
    return frame, sources


def freeze():
    frame, rows = roster()
    by = defaultdict(set)
    for r in rows:
        by[r["period"]].add(r["id"])
    assert [len(by[x]) for x in ("first", "greedy_S", "greedy_R", "greedy_T")] == [
        13,
        11,
        9,
        9,
    ]
    assert len(set.union(*(by[t] for t in PRE))) == 18
    write_csv(DEST / "selected.csv", rows, freeze=True)
    save(
        DEST / "frame.json",
        dict(
            design=sha(DESIGN),
            source=sha(BASE / "checked.json"),
            history=sha(BASE / "selected.csv"),
            first=sha(ARCHIVE),
            cohort=sha(PILOT),
            greedy={a: sha(GREEDY / a / "scores.csv") for a in ("ASRT", "WUM")},
            selected=sha(DEST / "selected.csv"),
            n=len(frame),
            queries=sorted(set.union(*by.values())),
            counts=dict(Counter(r["period"] for r in rows)),
        ),
        freeze=True,
    )
    print(
        "Confirmations",
        len(frame),
        "Identities",
        len(set(r["program"] for r in rows)),
        "Occurrences",
        len(rows),
    )


if __name__ == "__main__":
    freeze()
