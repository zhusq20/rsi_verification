"""Count the same events and recovered questions before and after the scale tests."""

from collections import Counter, defaultdict
from diagnostics import table, write_csv
from recovery_roster import DEST, PILOT, PRE, PERIODS
from selection import read, sha, save

METRICS = ("prior", "passed", "both", "narrow", "expanded", "full", "both_full")
ALL = (*PERIODS, "1-200", "1-300")
ROSTER = DEST / "selected.csv"


def load():
    meta = read(DEST / "verified.json")
    assert meta["plan"] == sha(DEST / "audit-plan.json")
    assert all(sha(DEST / (f + ".csv")) == h for f, h in meta["outputs"].items())
    assert sha(ROSTER) == read(DEST / "frame.json")["selected"]
    paths = {r["id"]: r for r in table(PILOT) if int(r["confirmed"])}
    tasks = set(paths)
    assert len(tasks) == 138
    old = {k for k, v in paths.items() if int(v["intersection"])}
    assert len(old) == 13
    scores = {r["program"]: r for r in table(DEST / "grades.csv")}
    use = table(ROSTER)
    assert len(scores) == 761 and len(use) == 1340
    periods = defaultdict(list)
    for r in use:
        q = r["id"]
        t = r["period"]
        z = scores[r["program"]]
        assert z["id"] == q and q in tasks
        r["scores"] = dict(prior=1, **{f: int(z[f]) for f in METRICS if f != "prior"})
        periods[t].append(r)
        if t in PRE:
            periods["1-300"].append(r)
            if t != PRE[-1]:
                periods["1-200"].append(r)
    assert len(periods["1-300"]) == 518
    return tasks, old, periods, scores


def coverage(sets, metric, n):
    def greedy(name):
        return sets["greedy_" + name]

    s, r, t = map(greedy, "SRT")
    union = s | r | t
    return dict(
        metric=metric,
        required=n,
        stored=len(sets["first"]),
        recent=len(sets["201-300"]),
        past=len(sets["1-300"]),
        **{k: len(greedy(k)) for k in "AWUMSRT"},
        union=len(union),
        common=len(s & r & t),
        S_only=len(s - r - t),
        R_only=len(r - t),
        T_only=len(t - r),
        replay_only=len((r | t) - s),
        outside_stored=len(union - sets["first"]),
        outside_recent=len(union - sets["201-300"]),
        outside_past=len(union - sets["1-300"]),
    )


def analyze(tasks, old, periods):
    summary = []
    recovered = []
    byid = []
    for f in METRICS:
        passing = {t: [r for r in periods[t] if r["scores"][f]] for t in ALL}
        prompts = {t: Counter() for t in ALL}
        for t, vs in passing.items():
            prompts[t].update(q for q, _ in set((r["id"], r["show"]) for r in vs))
        for n in (1, 2):
            sets = {t: {q for q in tasks if prompts[t][q] >= n} for t in ALL}
            row = coverage(sets, f, n)
            recovered.append(row)
        reachable = set(prompts["first"])
        for q in sorted(tasks):
            byid.append(
                dict(
                    id=q,
                    metric=f,
                    stored=int(q in old),
                    **{t: prompts[t][q] for t in ALL},
                )
            )
        for name, subset in (
            ("all", tasks),
            ("original_archive", old),
            ("original_other", tasks - old),
            ("matched", reachable),
            ("unmatched", tasks - reachable),
        ):
            for t in ALL:
                denom = (
                    2
                    if t == "first" or t.startswith("greedy_")
                    else {"1-300": 96, "1-200": 64}.get(t, 32)
                )
                v = [r for r in passing[t] if r["id"] in subset]
                ct = Counter(r["id"] for r in v)
                summary.append(
                    dict(
                        metric=f,
                        group=name,
                        tasks=len(subset),
                        period=t,
                        opportunities=denom * len(subset),
                        passes=len(v),
                        questions=len(ct),
                        prompts=sum(prompts[t][q] for q in subset),
                        both=sum(prompts[t][q] == 2 for q in subset),
                        programs=len({r["program"] for r in v}),
                    )
                )
    return summary, recovered, byid


def failures(scores):
    inputs = defaultdict(list)
    for r in table(DEST / "inputs.csv"):
        if not r["overlap"]:
            inputs[r["id"]].append(r)
    totals = []
    pertest = []
    for q in sorted(inputs):
        z = [r for r in scores.values() if r["id"] == q]
        assert z and all(len(r["first"]) == len(inputs[q]) for r in z)
        counts = {
            f: sum(int(r[f]) for r in z)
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
            )
        }
        for t in "WRT":
            counts["only_" + t] = sum(set(r["first"]) - {"P"} == {t} for r in z)
        totals.append(dict(id=q, programs=len(z), tests=len(inputs[q]), **counts))
        for i, case in enumerate(inputs[q]):
            pertest.append(
                dict(
                    id=q,
                    name=case["name"],
                    programs=len(z),
                    **{t: sum(r["first"][i] == t for r in z) for t in "PWRT"},
                    changed=sum(r["first"][i] != r["second"][i] for r in z),
                )
            )
    return totals, pertest


def main():
    tasks, old, periods, scores = load()
    summary, hits, byid = analyze(tasks, old, periods)
    per_task, per_test = failures(scores)
    outputs = {}
    for name, seq in (
        ("summary", summary),
        ("coverage", hits),
        ("prompts", byid),
        ("reasons", per_task),
        ("inputs-results", per_test),
    ):
        target = DEST / (name + ".csv")
        write_csv(target, seq, freeze=True)
        outputs[name] = sha(target)
    save(
        DEST / "report.json",
        dict(grade=sha(DEST / "verified.json"), outputs=outputs),
        freeze=True,
    )
    for r in hits:
        if r["required"] == 1:
            print(r)
    for r in summary:
        if (
            r["metric"] == "passed"
            and r["group"] == "all"
            and r["period"]
            in ("first", "1-300", "S", "R", "T", "greedy_S", "greedy_R", "greedy_T")
        ):
            print(r["period"], r["passes"], r["questions"], r["prompts"], r["both"])


if __name__ == "__main__":
    main()
