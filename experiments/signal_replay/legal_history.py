"""Recheck other same-prompt successes with the fixed small cases on 126 prompts."""

import argparse
from collections import defaultdict

from archive_audit import track
from diagnostics import RESULTS, table, write_csv
from freeze import original
from legal_audit import DEST, execute, read_cases, frame
from selection import save


def targets():
    pool, base = original()
    programs = {}
    rows, _ = track(pool, base, "A", 42, programs)
    archived = table(RESULTS / "archive/candidates.csv")
    assert [{k: str(v) for k, v in r.items()} for r in rows] == [
        r for r in archived if r["trajectory"] == "A-42"
    ]
    wanted = {(r["id"], int(r["show"])) for r in frame()}
    rows = [r for r in rows if (r["id"], r["show"]) in wanted]
    assert sum(r["first"] for r in rows) == 126
    return rows, {r["program"]: programs[r["program"]] for r in rows}


def run(workers, repeat):
    rows, requests = targets()
    checked = execute(requests, read_cases(), workers)
    historical = {r["program"]: r for r in table(RESULTS / "archive/checks.csv")}
    previous = {(r["id"], int(r["show"])): r for r in table(DEST / "checks.csv")}
    marked = []
    grouped = defaultdict(list)
    for r in rows:
        h = r["program"]
        statuses = checked[h]
        k = r["id"], r["show"]
        if r["first"]:
            assert previous[k]["statuses"] == statuses
        a = historical[h]
        small = int(set(statuses) == {"P"})
        obs = dict(
            id=r["id"],
            show=r["show"],
            step=r["step"],
            slot=r["slot"],
            first=r["first"],
            program=h,
            visits=r["requests"],
            public=int(a["public"]),
            strict=int(a["strict"]),
            statuses=statuses,
            small=small,
            public_small=small * int(a["public"]),
            intersection=small * int(a["strict"]),
        )
        marked.append(obs)
        grouped[k].append(obs)
    assert len(grouped) == 126
    suffix = "-repeat" if repeat else ""
    write_csv(DEST / f"choices{suffix}.csv", marked)
    summary = []
    for split in ("all", "drop_2748_3928", "two", "more"):
        keys = [
            k
            for k in grouped
            if split == "all"
            or (split == "drop_2748_3928" and k[0] not in {"train2748", "train3928"})
            or (split == "two" and int(previous[k]["public_n"]) == 2)
            or (split == "more" and int(previous[k]["public_n"]) > 2)
        ]
        for unit in ("prompt", "visit"):
            w = {k: grouped[k][0]["visits"] if unit == "visit" else 1 for k in keys}
            for field in ("strict", "small", "public_small", "intersection"):
                score = {k: [r[field] for r in grouped[k]] for k in keys}
                combined = dict(
                    frame=split,
                    unit=unit,
                    n=sum(w.values()),
                    outcome=field,
                    first=sum(w[k] * score[k][0] for k in keys),
                    latest=sum(w[k] * score[k][-1] for k in keys),
                    uniform=sum(w[k] * sum(score[k]) / len(score[k]) for k in keys),
                    upper_bound=sum(w[k] * max(score[k]) for k in keys),
                    all_pass=sum(w[k] * min(score[k]) for k in keys),
                )
                summary.append(combined)
                if split == "all":
                    print(combined)
    write_csv(DEST / f"choices-summary{suffix}.csv", summary)
    if repeat:
        before = table(DEST / "choices.csv")
        diff = {
            q["program"]
            for q, r in zip(before, marked, strict=True)
            if q["statuses"] != r["statuses"]
        }
        save(
            DEST / "choices-repeat.json",
            dict(
                programs=len(requests),
                occurrences=len(rows),
                checked=sum(map(len, checked.values())),
                changed=sorted(diff),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repeat", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    run(a.workers, a.repeat)
