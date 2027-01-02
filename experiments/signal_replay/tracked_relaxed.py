"""Sensitivity to automatically generated cases in archive and probe scores."""

from collections import defaultdict

from diagnostics import table, write_csv
from freeze import HERE
from selection import save, sha
from tracked_history import ROOT, SCORES, tasks
from tracked_paths import load_checks, timelines, PRE

DESIGN = HERE / "protocol/TRACKED_VALIDITY_zh.md"
METRICS = ("joint_small", "public_small", "intersection", "expanded")
PERIODS = ("first", "201-300", "1-300", "greedy_S", "greedy_R", "greedy_T")


def passed(row, metric):
    if set(row["small"]) != {"P"}:
        return False
    if metric == "joint_small":
        return row["tests"][:2] == "PP"
    if metric == "public_small":
        return set(row["tests"][:-10]) == {"P"}
    assert metric in ("intersection", "expanded")
    return bool(row[metric])


def main():
    cohort = tasks()
    scores, info = load_checks()
    by, changes = timelines(cohort, scores)
    a = [k for k, r in cohort.items() if int(r["confirmed"])]
    masks = dict(
        initial=a,
        direct=[k for k in a if int(cohort[k]["direct"])],
        screened_without_game=[
            k for k in a if not int(cohort[k]["risk"]) and k != "train3360"
        ],
        including_unclear=list(cohort),
    )
    log = defaultdict(dict)
    raw = {(r["model"], r["id"], r["show"]): r for r in table(SCORES)}
    lines = []
    for k in cohort:
        assert len(by[k, "1-300"]) == sum(len(by[k, m]) for m in PRE)
        for m in PERIODS:
            for metric in METRICS:
                displays = {r["show"] for r in by[k, m] if passed(r["grade"], metric)}
                if m.startswith("greedy") and metric != "expanded":
                    assert displays == {
                        j for j in ("0", "1") if int(raw[m[-1], k, j][metric])
                    }
                log[k, m][metric] = len(displays)
            v = log[k, m]
            assert (
                v["joint_small"]
                >= v["public_small"]
                >= v["intersection"]
                >= v["expanded"]
            )
            lines.append(dict(id=k, period=m, **v))
    rows = []
    for group, subset in masks.items():
        for f in METRICS:
            for n in (1, 2):
                good = {m: {k for k in subset if log[k, m][f] >= n} for m in PERIODS}
                s, r, t = (good["greedy_" + m] for m in "SRT")
                rows.append(
                    dict(
                        group=group,
                        tasks=len(subset),
                        metric=f,
                        required=n,
                        earliest=len(good["first"]),
                        recent=len(good["201-300"]),
                        past=len(good["1-300"]),
                        S=len(s),
                        R=len(r),
                        T=len(t),
                        R_only_vs_T=len(r - t),
                        T_only_vs_R=len(t - r),
                        replay_only=len((r | t) - s),
                        S_only=len(s - (r | t)),
                        all=len(s & r & t),
                        union=len(s | r | t),
                        outside_first=len((s | r | t) - good["first"]),
                        outside_recent=len((s | r | t) - good["201-300"]),
                        outside_past=len((s | r | t) - good["1-300"]),
                    )
                )
    write_csv(ROOT / "criteria.csv", lines, freeze=True)
    write_csv(ROOT / "sensitivity.csv", rows, freeze=True)
    save(
        ROOT / "criteria.json",
        dict(
            design=sha(DESIGN),
            roster=sha(ROOT / "checked.json"),
            raw=sha(SCORES),
            criteria=sha(ROOT / "criteria.csv"),
            summary=sha(ROOT / "sensitivity.csv"),
            changes=changes,
        ),
        freeze=True,
    )
    for r in rows[:8]:
        print(
            r["metric"],
            r["required"],
            *(
                r[f]
                for f in (
                    "earliest",
                    "recent",
                    "past",
                    "S",
                    "R",
                    "T",
                    "union",
                    "outside_first",
                    "replay_only",
                )
            ),
        )


if __name__ == "__main__":
    main()
