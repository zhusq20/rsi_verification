"""Check conditional rankings against raw traces without reusing the mask algorithm."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from game import (
    OUT,
    REF,
    SOURCE,
    Allocation,
    profile,
    selection,
    read,
    load,
    draws,
    lines,
    schedule,
    digest,
    requests,
)


def main():
    assert selection("C", profile(["PWWP"] * 24 + ["WPWP"] * 24), [0, 1, 2, 3]) == [
        0,
        2,
        1,
        3,
    ]
    assert selection("C", profile(["WPWP"] * 48), [0, 1, 2, 3]) == [0, 2, 1, 3]
    hist = {q["id"]: [] for q in load("train")}
    assert set(hist).isdisjoint(q["id"] for q in load("test"))
    with ThreadPoolExecutor(8) as pool:
        for rows in pool.map(
            lines, [SOURCE / "A" / f"batch-{n}.jsonl" for n in range(1, 384)]
        ):
            for r in rows:
                hist[r["id"]].append(r["scores"])
    base = Allocation("H")
    cond = Allocation("C")
    evidence = Counter()
    for step, qs in enumerate(schedule(), 1):
        ids = [q["id"] for q in qs]
        original, rank = draws(step)
        h, r1 = base.decide(step, ids)
        c, r2 = cond.decide(step, ids)
        assert (
            rank == r1 == r2
            and [h, r1] == read(REF / "H" / f"step-{step}.json")["decision"]
        )
        for q, x, y, z in zip(ids, original, h, c, strict=True):
            assert x[0] == y[0] == z[0] and sorted(z) == [0, 1, 2, 3]
            for d in (1, 2, 3):
                sub = [s for s in hist[q] if all(s[j] == "P" for j in z[:d])]
                others = [j for j in x if j not in z[:d]]
                best = max(
                    others,
                    key=lambda j: (
                        sum(s[j] == "W" for s in sub),
                        sum(s[j] == "W" for s in hist[q]),
                    ),
                )
                assert best == z[d]
                evidence[f"changed_{d + 1}"] += int(y[d] != z[d])
                evidence[f"zero_support_{d + 1}"] += int(not sub)
        for arm, order in [("C", c), ("H", h)]:
            queried = []

            def query(jobs):
                queried.extend(jobs)
                return [hist[ids[i // 4]][i % 4][j] for i, j in jobs]

            requests(arm, order, rank, query)
            assert 48 <= len(queried) <= 72 and len(set(queried)) == len(queried)
    assert read(OUT / "plan.json")["reference_result"] == digest(REF / "result.json")
    assert evidence["changed_2"] == 185
    print(dict(evidence), flush=True)


if __name__ == "__main__":
    main()
