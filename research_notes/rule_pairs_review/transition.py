"""Separate new use from previous positive feedback on the same training task."""

from dynamics import base, write, terminal, root, read, code
import csv
import collections
import json


def training():
    seen = collections.defaultdict(set)
    bucket = collections.defaultdict(collections.Counter)
    with (base / "diagnostic.csv").open() as f:
        it = csv.DictReader(f)
        for r in it:
            group = [r, next(it), next(it), next(it)]
            arm, s, k, v = r["arm"], int(r["step"]), r["id"], r["show"]
            assert all(
                (z["arm"], z["step"], z["id"], z["show"]) == (arm, str(s), k, v)
                for z in group
            )
            count = bucket[arm, (s - 1) // 50]
            hist = seen[arm, k]
            hits = [z for z in group if z["direct"] == "True"]
            count["available"] += int(not hist)
            count["new"] += int(not hist and bool(hits))
            count["new_pos"] += int(not hist and any(float(z["adv"]) > 0 for z in hits))
            count["unseen_version"] += int(v not in hist and bool(hits))
            count["groups"] += int(bool(hits))
            count["both_in_group"] += int(any(int(z["both"]) for z in group))
            for z in hits:
                count["other_negative"] += int(float(z["other_adv"]) < 0)
                count["shown_positive"] += int(float(z["shown_adv"]) > 0)
                count["switch_to_negative"] += int(
                    float(z["shown_adv"]) > 0 and float(z["other_adv"]) < 0
                )
                if float(z["adv"]) > 0:
                    hist.add(v)
    write(
        "history.csv",
        [
            dict(arm=a, start=w * 50 + 1, end=(w + 1) * 50, **d)
            for (a, w), d in bucket.items()
        ],
    )


def heldout():
    scores = {
        (r["arm"], int(r["step"]), r["task"]): r["result"]
        for r in csv.DictReader(open("judgments.csv"))
    }
    pairs = read(root / "eval.jsonl")
    out = []
    for arm, s in json.loads((root / "evaluation/complete.json").read_text()):
        rows = {
            r["id"]: r
            for f in (root / "evaluation" / f"{arm}-{s}").glob("part-*.jsonl")
            for r in read(f)
        }
        for p in pairs:
            k = p["id"]
            a, b = [rows[f"{k}-{j}"] for j in (0, 1)]

            def label(r, j):
                if not r["valid"]:
                    return "invalid"
                if r["T"]:
                    return "all"
                if r["W"] and r["tests"][1] == "pass":
                    return "both"
                if not r["W"]:
                    return "miss"
                if terminal(code(r)) == p["pair"][j][1].split():
                    return "direct"
                return "shown_only"

            out.append(
                dict(
                    arm=arm,
                    step=s,
                    task=k,
                    review=scores.get((arm, s, k), "not_candidate"),
                    A=label(a, 0),
                    B=label(b, 1),
                )
            )
    write("panel.csv", out)
    added = {
        k
        for (arm, s, k), v in scores.items()
        if arm == "matched"
        and s == 300
        and v == "confirmed"
        and scores.get((arm, 200, k)) != "confirmed"
    }
    for s in (0, 100, 200, 300, 400):
        selected = [
            r
            for r in out
            if r["arm"] in ("initial", "matched")
            and r["step"] == s
            and r["task"] in added
        ]
        print(
            s,
            collections.Counter(r[j] for r in selected for j in "AB"),
            collections.Counter(sum(r[j] == "direct" for j in "AB") for r in selected),
        )


if __name__ == "__main__":
    training()
    heldout()
