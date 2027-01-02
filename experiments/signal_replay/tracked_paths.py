"""Report per-task coverage, positive scores, and overlap with actual greedy solutions."""

from collections import defaultdict, Counter

from diagnostics import RESULTS, SCORES, table, write_csv
from selection import read, save, sha
from tracked_history import DESIGN, PRIOR, ROOT, PRE, LATE, tasks

GREEDY = tuple("greedy_" + m for m in "ASRT")
PERIODS = (*PRE, "1-200", "1-300", "first", *LATE, *GREEDY)


def load_checks():
    info = read(ROOT / "checked.json")
    header = read(ROOT / "audit-plan.json")
    assert header["baseline"] == sha(PRIOR) and header["design"] == sha(DESIGN)
    assert header["selected"] == sha(ROOT / "selected.csv")
    assert info["plan"] == sha(ROOT / "audit-plan.json")
    assert all(sha(ROOT / n) == h for n, h in info["files"].items())
    versions = []
    costs = []
    for flag in ("", "-repeat"):
        scores = {r["program"]: r for r in table(ROOT / f"scores{flag}.csv")}
        extra = {r["program"]: r for r in table(ROOT / f"upstream{flag}.csv")}
        assert len(scores) == header["programs"]
        cost = Counter(n=len(scores), further=len(extra))
        for h, r in scores.items():
            assert bool(int(r["strict"])) == (set(r["tests"]) == {"P"})
            assert bool(int(r["intersection"])) == (
                set(r["tests"] + r["small"]) == {"P"}
            )
            cost.update(original=len(r["tests"]), small=len(r["small"]))
            z = extra.get(h)
            if z:
                assert z["id"] == r["id"]
                for f in ("private", "generated"):
                    assert len(z[f]) == int(z[f + "_n"]) or z[f][-1] != "P"
                    cost[f] += len(z[f])
                assert bool(int(z["expanded"])) == (
                    set(z["private"] + z["generated"]) <= {"P"}
                )
            elif int(r["intersection"]):
                raise ValueError("missing additional checks")
            r["expanded"] = int(r["intersection"]) * int(z["expanded"] if z else 0)
            for f in ("strict", "intersection", "recheck"):
                r[f] = int(r[f])
            cost["both_training_pass"] += r["recheck"]
            if z:
                r.update(private=z["private"], generated=z["generated"])
        versions.append(scores)
        costs.append(dict(cost))
    scores, b = versions
    assert sorted(scores) == sorted(b)
    changes = []
    for h, a in scores.items():
        assert a["id"] == b[h]["id"]
        if a != b[h]:
            changes.append(
                dict(
                    program=h,
                    id=a["id"],
                    differences={k: [a[k], b[h][k]] for k in a if a[k] != b[h][k]},
                )
            )
        for f in ("strict", "intersection", "expanded"):
            a["both_" + f] = a[f] * b[h][f]
    return scores, dict(costs=costs, changes=changes)


def timelines(cohort, scores):
    by = defaultdict(list)
    earliest = {}
    mismatch = []
    route = table(ROOT / "selected.csv")
    assert {r["program"] for r in route} == set(scores)
    for r in route:
        h, m, k = r["program"], r["period"], r["id"]
        assert k in cohort and k == scores[h]["id"]
        r["grade"] = scores[h]
        if m == "201-300":
            earliest.setdefault((k, int(r["show"])), r)
        if m in GREEDY:
            if int(r["greedy_pass"]) != r["grade"]["intersection"]:
                mismatch.append([k, m, h])
        elif m in PRE:
            by[k, "1-300"].append(r)
            if m != "201-300":
                by[k, "1-200"].append(r)
        by[k, m].append(r)
    for (k, j), r in sorted(earliest.items()):
        by[k, "first"].append(r)
    bank = {
        (r["id"], int(r["show"])): r["program"]
        for r in table(RESULTS / "full-bank/first.csv")
        if r["id"] in cohort
    }
    assert bank == {k: r["program"] for k, r in earliest.items()}
    return by, mismatch


def summarize(k, m, rows):
    out = dict(
        id=k,
        period=m,
        joint=len(rows),
        joint_both=int(len({r["show"] for r in rows}) == 2),
    )
    for f in (
        "strict",
        "intersection",
        "expanded",
        "both_strict",
        "both_intersection",
        "both_expanded",
    ):
        passing = [r for r in rows if r["grade"][f]]
        out[f] = len(passing)
        out[f + "_positive"] = sum(r["positive"] == "1" for r in passing)
        out[f + "_both_displays"] = int(len({r["show"] for r in passing}) == 2)
    if m not in GREEDY:
        out["positive"] = sum(r["positive"] == "1" for r in rows)
        out["all_paid"] = len(rows) - out["positive"]
    else:
        out["positive"] = 0
        out["all_paid"] = 0
    return out


def partitions(cohort, by):
    initial = [k for k, r in cohort.items() if int(r["confirmed"])]
    yield "initial", initial
    yield "initial_direct", [k for k in initial if int(cohort[k]["direct"])]
    yield "initial_screened", [k for k in initial if not int(cohort[k]["risk"])]
    yield "including_unclear", list(cohort)
    for f in ("first", "1-300", "201-300", "1-200"):
        good = {k for k in initial if by[k, f]["intersection"]}
        yield f + "_pass", [k for k in initial if k in good]
        yield f + "_fail", [k for k in initial if k not in good]
    yield "initial_absent", [k for k in initial if not int(cohort[k]["archive"])]
    yield (
        "initial_other_history",
        [
            k
            for k in initial
            if int(cohort[k]["archive"]) and not int(cohort[k]["intersection"])
        ],
    )


def summarize_subset(name, ids, m, data):
    subset = [data[k, m] for k in ids]
    out = dict(group=name, period=m, tasks=len(ids))
    for field in subset[0]:
        if field in ("id", "period"):
            continue
        out[field] = sum(r[field] for r in subset)
        if not field.endswith(("_displays", "_both")):
            out[field + "_tasks"] = sum(r[field] > 0 for r in subset)
    return out


def overlap(label, ids, m, f, by, replay):
    def programs(k, where):
        return {r["program"] for r in by[k, where] if r["grade"][f]}

    results = Counter()
    for k in ids:
        greedy = programs(k, "greedy_" + m)
        now = programs(k, m)
        archive = programs(k, "first")
        history = programs(k, "1-300")
        results.update(
            both=int(bool(greedy and now)),
            neither=int(not greedy and not now),
            greedy_only=int(bool(greedy) and not now),
            sample_only=int(bool(now) and not greedy),
            greedy_equals_sample=int(bool(greedy & now)),
            greedy_equals_first=int(bool(greedy & archive)),
            greedy_equals_replay=int(bool(greedy & replay[m])),
            greedy_equals_history=int(bool(greedy & history)),
            sample_equals_history=int(bool(now & history)),
            sample_equals_replay=int(bool(now & replay[m])),
        )
    assert sum(
        results[x] for x in ("both", "neither", "greedy_only", "sample_only")
    ) == len(ids)
    return dict(group=label, arm=m, metric=f, tasks=len(ids), **dict(results))


def main():
    cohort = tasks()
    scores, info = load_checks()
    by, greedy_mismatch = timelines(cohort, scores)
    assert len(cohort) == 156
    data = {(k, m): summarize(k, m, by[k, m]) for k in cohort for m in PERIODS}
    changes = []
    for k, r in cohort.items():
        assert int(r["archive"]) == data[k, "first"]["joint"]
        if int(r["intersection"]) != data[k, "first"]["intersection"] or bool(
            int(r["best_intersection"])
        ) != bool(data[k, "201-300"]["intersection"]):
            changes.append(k)
    replay = defaultdict(set)
    for s in table(SCORES / "replays.csv"):
        k = s["id"]
        if k not in cohort:
            continue
        (r,) = [r for r in by[k, "first"] if r["show"] == s["show"]]
        assert r["step"] == s["source_step"]
        replay[s["model"]].add(r["program"])
    summaries = []
    overlaps = []
    for group, ids in partitions(cohort, data):
        if not ids:
            continue
        for m in PERIODS:
            summaries.append(summarize_subset(group, ids, m, data))
        for m in "SRT":
            for f in ("strict", "intersection", "expanded"):
                overlaps.append(overlap(group, ids, m, f, by, replay))
    for name, rows in zip(
        ("tasks", "summary", "overlap"),
        (list(data.values()), summaries, overlaps),
        strict=True,
    ):
        write_csv(ROOT / f"{name}.csv", rows, freeze=True)
    save(
        ROOT / "report.json",
        dict(
            **info,
            checks=sha(ROOT / "checked.json"),
            greedy_mismatch=greedy_mismatch,
            first_changes=changes,
            outputs={
                f: sha(ROOT / f) for f in ("tasks.csv", "summary.csv", "overlap.csv")
            },
        ),
        freeze=True,
    )
    print(
        "new test discrepancies",
        len(info["changes"]),
        len(greedy_mismatch),
        len(changes),
    )
    print("period joint strict intersection positive expanded")
    for r in summaries:
        if r["group"] == "initial":
            print(
                r["period"],
                *(
                    r[f + "_tasks"]
                    for f in (
                        "joint",
                        "strict",
                        "intersection",
                        "intersection_positive",
                        "expanded",
                    )
                ),
            )


if __name__ == "__main__":
    main()
