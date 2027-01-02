"""Assess sensitivity to model execution resource limits. Preserve every eligible id."""

from collections import defaultdict, Counter
from diagnostics import table, write_csv
from recovery_resources import OUT, DEST
from selection import read, save, sha


def report():
    meta = read(OUT / "complete.json")
    assert meta["plan"] == sha(OUT / "plan.json")
    assert all(sha(OUT / t) == h for t, h in meta["outputs"].items())
    roster = table(OUT / "roster.csv")
    tasks = {r["program"]: r["id"] for r in roster}
    index = defaultdict(list)
    for r in table(DEST / "inputs.csv"):
        if not r["overlap"]:
            index[r["id"]].append(int(r["ambiguous_bound"]))
    grades = {
        r["program"]: r["first"]
        for r in table(DEST / "grades.csv")
        if r["program"] in tasks
    }
    audits = {"main": grades}
    for phase, f in [
        ("baseline", "baseline-checks"),
        ("large", "larger-checks"),
        ("repeat", "larger-repeat"),
    ]:
        seq = table(OUT / (f + ".csv"))
        assert len(seq) == 63 and {r["program"]: r["id"] for r in seq} == tasks
        audits[phase] = {r["program"]: r["status"] for r in seq}
    audits["stable"] = {h: audits["large"][h] + audits["repeat"][h] for h in tasks}
    transitions = []
    summary = []
    for phase, by in audits.items():
        for criterion in ["full", "narrow"]:

            def success(h, status):
                flags = index[tasks[h]]
                assert len(status) in (len(flags), 2 * len(flags))
                return all(
                    ch == "P"
                    for i, ch in enumerate(status)
                    if criterion == "full" or not flags[i % len(flags)]
                )

            passes = {h for h, s in by.items() if success(h, s)}
            old = {h for h, s in grades.items() if success(h, s)}
            for h in sorted(old ^ passes):
                transitions.append(
                    dict(
                        phase=phase,
                        criterion=criterion,
                        id=tasks[h],
                        program=h,
                        previous=int(h in old),
                        now=int(h in passes),
                    )
                )
            included = defaultdict(Counter)
            for r in roster:
                if r["program"] in passes:
                    included[r["period"]][r["id"]] += 1
            for n in [1, 2]:

                def frame(m):
                    t = "first" if m == "first" else "greedy_" + m
                    return {q for q, z in included[t].items() if z >= n}

                kept = frame("first")
                union = set.union(*(frame(m) for m in "SRT"))
                summary.append(
                    dict(
                        phase=phase,
                        criterion=criterion,
                        required=n,
                        programs=len(passes),
                        first=len(kept),
                        **{m: len(frame(m)) for m in "AWUMSRT"},
                        union=len(union),
                        outside=len(union - kept),
                        gain=len(passes - old),
                        loss=len(old - passes),
                    )
                )
        print(phase, Counter(c for v in by.values() for c in v))
        print(summary[-4], summary[-3])
    write_csv(OUT / "summary.csv", summary, freeze=True)
    save(
        OUT / "resources.json",
        dict(
            source=sha(OUT / "complete.json"),
            summary=sha(OUT / "summary.csv"),
            transitions=transitions,
        ),
        freeze=True,
    )


if __name__ == "__main__":
    report()
