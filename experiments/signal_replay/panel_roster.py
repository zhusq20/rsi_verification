"""Freeze scale-test eligibility for the complete-prompt panels, without opening code."""

from collections import Counter
from diagnostics import RESULTS, table, write_csv
from freeze import HERE
from selection import sha, save

DEST = RESULTS / "panel-scale"
DESIGN = HERE / "protocol/DEVELOPMENT_SCALE_zh.md"
PANELS = ("original", "supplement")
SIZES = dict(original=214, supplement=256)
EXPECTED = dict(original=(55, 248, 487), supplement=(59, 266, 482))
PRIMARY = RESULTS / "development"
FACTOR = RESULTS / "factorial-42/development"


def prepare(panel):
    path = DEST / panel
    prev = PRIMARY / panel / "programs.csv"
    other = FACTOR / panel / "programs.csv"
    base = FACTOR / panel / "roster.csv"
    sources = {str(p.relative_to(RESULTS)): sha(p) for p in (prev, other, base)}
    codes = {(r["model"], r["id"]): r for r in table(base)}
    assert len(codes) == 3 * SIZES[panel]
    rows = []
    seen = set()

    def register(m, seed, r, h, strict):
        name = (m, seed, r["id"])
        assert name not in seen
        seen.add(name)
        member = int(r["intersection"])
        assert member == int(r["expanded"]) * int(r["constructed"])
        assert member <= strict and (not member or len(h) == 64)
        rows.append(
            dict(
                panel=panel,
                model=m,
                seed=seed,
                id=r["id"],
                strict=strict,
                previous=member,
                program=h if member else "",
            )
        )

    for r in table(prev):
        register(r["model"], int(r["seed"]), r, r["program"], int(r["original"]))
    reference = {r["id"]: r for r in rows if r["model"] == "S"}
    for r in table(other):
        m, k = r["model"], r["id"]
        if m == "S":
            assert int(r["intersection"]) == reference[k]["previous"]
            assert int(r["strict"]) == reference[k]["strict"]
            continue
        match = codes[m, k]
        assert match["strict"] == r["strict"] and match["seed"] == "42"
        register(m, 42, r, match["program"], int(r["strict"]))
    assert len(rows) == 13 * SIZES[panel] and set(
        Counter(x["id"] for x in rows).values()
    ) == {13}
    pool = [x for x in rows if x["program"]]
    ids = sorted({x["id"] for x in pool})
    unique = len({x["program"] for x in pool})
    assert (len(ids), unique, len(pool)) == EXPECTED[panel]
    write_csv(path / "selected.csv", rows, freeze=True)
    save(
        path / "frame.json",
        dict(
            panel=panel,
            study=sha(DESIGN),
            sources=sources,
            questions=ids,
            units=len(rows),
            unique=unique,
            passes=len(pool),
            roster=sha(path / "selected.csv"),
        ),
        freeze=True,
    )
    print(panel, len(rows), len(ids), unique, len(pool))
    return ids


if __name__ == "__main__":
    for panel in PANELS:
        prepare(panel)
