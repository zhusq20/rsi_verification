"""Exploratory paired transitions from the initial policy. No new generations."""

import csv
from collections import Counter
from blind import read, root


def original(arm):
    name = "initial-0" if arm == "initial" else f"{arm}-400"
    rows = [
        r
        for f in (root / "evaluation" / name).glob("part-*.jsonl")
        for r in read(f)
        if r["id"].endswith("-full")
    ]
    assert len(rows) == len({r["id"] for r in rows}) == 214
    return {
        r["id"].removesuffix("-full"): "all"
        if r["T"]
        else "public_only"
        if r["W"]
        else "fail"
        for r in rows
    }


arms = ["initial", "matched", "independent"]
full = {arm: original(arm) for arm in arms}
with open("panel.csv") as f:
    panel = {(r["arm"], int(r["step"]), r["task"]): r for r in csv.DictReader(f)}
rows = []
for k in sorted(full["initial"]):
    start = panel.get(("initial", 0, k))
    ok = start is not None and start["A"] == start["B"] == "all"
    if not ok and full["initial"][k] != "all":
        continue
    item = dict(
        task=k,
        initial_both_all=int(ok),
        initial_original_all=int(full["initial"][k] == "all"),
    )
    for arm in arms[1:]:
        item[arm + "_review"] = panel[arm, 400, k]["review"] if ok else ""
        item[arm + "_original"] = full[arm][k] if item["initial_original_all"] else ""
    rows.append(item)
with open("retention.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for arm in arms[1:]:
    for field in ("review", "original"):
        print(
            arm,
            field,
            Counter(r[arm + "_" + field] for r in rows if r[arm + "_" + field]),
        )
