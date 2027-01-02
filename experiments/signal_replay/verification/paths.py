"""Audit the history search, answer-level checks, and task-level overlaps."""

from collections import Counter, defaultdict
from . import ROOT, BASE, PILOT, obj, rows, prompt, sha, total


def paths():
    base = ROOT / "tracked/history"
    parent = ROOT / "tracked/pilot/paths.csv"
    plan = obj(base / "audit-plan.json")
    checked = obj(base / "checked.json")
    report = obj(base / "report.json")
    criteria = obj(base / "criteria.json")
    assert plan["baseline"] == sha(parent)
    assert plan["design"] == sha(BASE / "protocol/TRACKED_HISTORY_zh.md")
    assert criteria["design"] == sha(BASE / "protocol/TRACKED_VALIDITY_zh.md")
    assert plan["selected"] == sha(base / "selected.csv")
    assert checked["plan"] == sha(base / "audit-plan.json")
    assert report["checks"] == criteria["roster"] == sha(base / "checked.json")
    for f, h in {**checked["files"], **report["outputs"]}.items():
        assert h == sha(base / f)
    assert criteria["summary"] == sha(base / "sensitivity.csv")
    assert criteria["criteria"] == sha(base / "criteria.csv")
    subjects = {
        r["id"]: r for r in rows(parent) if int(r["confirmed"]) or int(r["unclear"])
    }
    initial = {k for k, r in subjects.items() if int(r["confirmed"])}
    assert (len(subjects), len(initial)) == (156, 138)
    assert all(
        n == 156 * (2 if m.startswith("greedy") else 32)
        for m, n in plan["observations"].items()
    )
    assert len(plan["observations"]) == 14
    for kind in ("scores", "upstream"):
        assert sha(base / f"{kind}.csv") == sha(base / f"{kind}-repeat.csv")
    scores = {r["program"]: r for r in rows(base / "scores.csv")}
    extra = {r["program"]: r for r in rows(base / "upstream.csv")}
    assert len(scores) == plan["programs"] == 2581 and len(extra) == 757
    grades = {}
    costs = Counter()
    for h, r in scores.items():
        t, s = r["tests"], r["small"]
        assert t[:2] == "PP" and len(t) >= 12 and s
        costs.update(original=len(t), small=len(s))
        valid = set(t + s) == {"P"}
        assert (h in extra) == valid == bool(int(r["intersection"]))
        more = False
        if h in extra:
            z = extra[h]
            assert z["id"] == r["id"] and not z["private"] and z["private_n"] == "0"
            g = z["generated"]
            costs["generated"] += len(g)
            more = set(g) <= {"P"}
            assert len(g) == int(z["generated_n"]) or g[-1] != "P"
            assert more == bool(int(z["expanded"]))
        grades[h] = dict(
            joint=True,
            strict=set(t) == {"P"},
            joint_small=set(s) == {"P"},
            public_small=set(t[:-10] + s) == {"P"},
            intersection=valid,
            expanded=more,
        )
    assert costs == dict(original=33581, small=32329, generated=44086)
    path = defaultdict(list)
    candidates = defaultdict(list)
    ids = set()
    for r in rows(base / "selected.csv"):
        m, h, k = r["period"], r["program"], r["id"]
        assert k == scores[h]["id"] and k in subjects
        ids.add(h)
        if m.startswith("greedy"):
            assert int(r["greedy_pass"]) == grades[h]["intersection"]
        else:
            t = int(r["step"])
            assert int(r["positive"]) == int(int(r["paid"]) < 4)
            assert 1 <= int(r["joint"]) <= int(r["paid"]) <= int(r["shown"]) <= 4
            if t <= 300:
                path["1-300", k].append(r)
                if t <= 200:
                    path["1-200", k].append(r)
                else:
                    candidates[prompt(r)].append(r)
        path[m, k].append(r)
    assert ids == scores.keys()
    first = {
        p: min(v, key=lambda r: (int(r["step"]), int(r["slot"])))
        for p, v in candidates.items()
    }
    anchor = {
        prompt(r): r["program"]
        for r in rows(ROOT / "full-bank/first.csv")
        if r["id"] in subjects
    }
    assert {p: r["program"] for p, r in first.items()} == anchor
    for (k, j), r in first.items():
        path["first", k].append(r)

    def get(m, k, f):
        return [r for r in path[m, k] if grades[r["program"]][f]]

    by_task = {}
    for r in rows(base / "tasks.csv"):
        m, k = r["period"], r["id"]
        assert k in subjects
        by_task[m, k] = r
        for f in ("joint", "strict", "intersection", "expanded"):
            a = get(m, k, f)
            assert len(a) == int(r[f])
            if f != "joint":
                assert len(a) == int(r["both_" + f])
                assert int(r[f + "_positive"]) == sum(x["positive"] == "1" for x in a)
                assert int(r[f + "_both_displays"]) == int(
                    len({x["show"] for x in a}) == 2
                )
    assert len(by_task) == 156 * 17
    for r in rows(base / "criteria.csv"):
        for f in ("joint_small", "public_small", "intersection", "expanded"):
            a = get(r["period"], r["id"], f)
            assert int(r[f]) == len({x["show"] for x in a})
    strata = {
        "initial": initial,
        "direct": {k for k in initial if int(subjects[k]["direct"])},
        "screened_without_game": {
            k for k in initial if not int(subjects[k]["risk"]) and k != "train3360"
        },
        "including_unclear": set(subjects),
    }
    estimates = {}
    for r in rows(base / "sensitivity.csv"):
        u, f, n = strata[r["group"]], r["metric"], int(r["required"])
        assert len(u) == int(r["tasks"])

        def good(m):
            return {k for k in u if len({x["show"] for x in get(m, k, f)}) >= n}

        prior, recent, past = map(good, ("first", "201-300", "1-300"))
        s, r0, t = [good("greedy_" + m) for m in "SRT"]
        union = s | r0 | t
        vals = dict(
            earliest=prior,
            recent=recent,
            past=past,
            S=s,
            R=r0,
            T=t,
            union=union,
            all=s & r0 & t,
            outside_first=union - prior,
            outside_recent=union - recent,
            outside_past=union - past,
            replay_only=(r0 | t) - s,
            S_only=s - (r0 | t),
            R_only_vs_T=r0 - t,
            T_only_vs_R=t - r0,
        )
        assert all(len(v) == int(r[name]) for name, v in vals.items())
        if n == 1 and r["group"] == "initial":
            estimates[f] = [
                len(vals[t])
                for t in (
                    "earliest",
                    "recent",
                    "past",
                    "S",
                    "R",
                    "T",
                    "union",
                    "outside_first",
                )
            ]
    assert estimates == {
        "joint_small": [18, 21, 28, 13, 14, 12, 15, 0],
        "public_small": [16, 18, 24, 12, 12, 11, 13, 0],
        "intersection": [13, 14, 18, 11, 9, 9, 11, 0],
        "expanded": [10, 11, 16, 7, 6, 5, 8, 0],
    }
    known = {k for k in initial if get("first", k, "intersection")}
    earlier = {k for k in initial if get("1-300", k, "intersection")}
    assert len(known) == 13 and len(earlier) == 18
    strata.update(
        first_pass=known,
        first_fail=initial - known,
        **{"1-300_fail": initial - earlier},
    )
    summary = {}
    for r in rows(base / "summary.csv"):
        g = r["group"]
        if g not in strata:
            continue
        a = [by_task[r["period"], k] for k in strata[g]]
        assert int(r["tasks"]) == len(a)
        for f in (
            "joint",
            "strict",
            "intersection",
            "intersection_positive",
            "expanded",
        ):
            assert int(r[f]) == total(a, f)
            assert int(r[f + "_tasks"]) == sum(int(x[f]) > 0 for x in a)
        summary[g, r["period"]] = [
            int(r[x])
            for x in (
                "intersection_tasks",
                "intersection",
                "intersection_positive_tasks",
                "intersection_positive",
            )
        ]
    assert summary["initial", "1-300"] == [18, 518, 17, 218]
    assert summary["first_pass", "1-300"] == [13, 507, 13, 213]
    assert [summary["first_fail", m][1] for m in "SRT"] == [2, 3, 0]
    replay = defaultdict(set)
    for r in rows(PILOT / "replays.csv"):
        if r["id"] in subjects:
            replay[r["model"]].add(anchor[prompt(r)])
    for r in rows(base / "overlap.csv"):
        if r["group"] not in strata:
            continue
        m, f = r["arm"], r["metric"]
        counts = Counter()
        for k in strata[r["group"]]:

            def codes(p):
                return {x["program"] for x in get(p, k, f)}

            a, b = codes(m), codes("greedy_" + m)
            counts[
                "both"
                if a and b
                else "sample_only"
                if a
                else "greedy_only"
                if b
                else "neither"
            ] += 1
            for name, xs in (("greedy", b), ("sample", a)):
                for source, ys in (
                    ("first", codes("first")),
                    ("history", codes("1-300")),
                    ("sample", a),
                    ("replay", replay[m]),
                ):
                    field = name + "_equals_" + source
                    if field in r:
                        counts[field] += int(bool(xs & ys))
        assert all(int(r[key]) == n for key, n in counts.items())
    return dict(
        criteria=estimates,
        trajectories={m: summary["initial", m] for m in ("1-300", *"WSRT")},
    )
