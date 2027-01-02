"""Exploratory join after all one-step branches have completed."""

from collections import defaultdict
from statistics import mean, median
from diagnostics import RESULTS, table, write_csv
from diagnostics import SCORES
from selection import read


def aggregate():
    proof = read(SCORES / "one-step-check.json")
    assert proof["exact"] and proof["max_norm_diff"] == 0
    archive = table(RESULTS / "archive/candidates.csv")
    pool = {
        (r["id"], r["show"], r["step"], r["slot"]): r["program"]
        for r in archive
        if r["trajectory"] == "A-42"
    }
    bank = {
        (r["id"], r["show"]): r["program"]
        for r in archive
        if r["trajectory"] == "A-42" and int(r["first"])
    }
    checks = {r["program"]: r for r in table(RESULTS / "archive/checks.csv")}
    exp = {
        r["program"]: int(r["expanded"])
        for r in table(RESULTS / "upstream/expanded-archive.csv")
    }
    events = {
        (r["step"], r["id"], r["show"]): int(r["direct"])
        for r in table(RESULTS / "online-42-S/events.csv")
    }
    fields = table(SCORES / "one-step.csv")
    rows = []
    for r in fields:
        k = r["id"], r["show"]
        h = bank[k]
        other = pool[(*k, r["other_step"], r["other_slot"])] if r["other_step"] else ""
        assert (other != "") == (r["T_other"] != "")
        direct = events[(r["step"], *k)]
        focus = dict(
            step=r["step"],
            id=k[0],
            show=k[1],
            direct=direct,
            program=h,
            strict=int(checks[h]["strict"]),
            expanded=exp[h],
            public=int(checks[h]["public"]),
            alternative=other,
            other_strict=int(checks[other]["strict"]) if other else "",
            other_expanded=exp[other] if other else "",
        )
        for a, b in [("T", "R"), ("H", "S"), ("T", "S"), ("H", "T")]:
            for m in ("history", "wrong", "history_gap", "other", "other_gap"):
                x, y = r[a + "_" + m], r[b + "_" + m]
                focus[f"{a}{b}_{m}"] = float(x) - float(y) if x else ""
        rows.append(focus)
    write_csv(SCORES / "local-quality.csv", rows)
    summaries = []
    for field in (
        "all",
        "strict",
        "expanded",
        "public",
        "other_strict",
        "other_expanded",
        "four_literal",
    ):
        for level in ["all"] if field == "all" else [0, 1]:
            keep = (
                rows
                if field == "all"
                else [
                    r
                    for r in rows
                    if (int(r["direct"] == 4) if field == "four_literal" else r[field])
                    == level
                ]
            )
            for metric in (
                "TR_history_gap",
                "TR_history",
                "TR_wrong",
                "TR_other_gap",
                "TS_history_gap",
                "HS_history_gap",
                "HT_history_gap",
                "HT_history",
                "HT_wrong",
            ):
                group = [r for r in keep if r[metric] != ""]
                if not group:
                    continue
                for weight in ("step", "id", "event"):
                    grouped = defaultdict(list)
                    for i, r in enumerate(group):
                        grouped[i if weight == "event" else r[weight]].append(r[metric])
                    vals = [mean(t) for t in grouped.values()]
                    item = dict(
                        field=field,
                        level=level,
                        metric=metric,
                        unit=weight,
                        n=len(vals),
                        events=len(group),
                        tasks=len({r["id"] for r in group}),
                        positive=sum(v > 0 for v in vals),
                        zero=sum(v == 0 for v in vals),
                        mean=mean(vals),
                        median=median(vals),
                    )
                    summaries.append(item)
                    if (
                        metric == "TR_history_gap"
                        and weight == "step"
                        and field in ("all", "strict", "expanded", "four_literal")
                    ):
                        print(item)
    write_csv(SCORES / "local-summary.csv", summaries)


if __name__ == "__main__":
    aggregate()
