"""Recompute advantage flows with direct standardization of individual labels."""

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from statistics import mean, stdev, median
from . import ROOT, BASE, rows, obj, sha, matches, group


PATH = ROOT / "coefficient"
TYPES = ("relief", "removed", "other_survivor", "verified")
COUNTS = ("spared", "downgraded", "raised_other", "raised_verified")


@lru_cache(None)
def account(status):
    assert len(status) == 4 and set(status) <= set(range(4))

    def adv(c):
        y = [int(a >= c) for a in status]
        return [(a - mean(y)) / (stdev(y) + 1e-6) for a in y]

    old, new = adv(1), adv(2)
    out = Counter()
    for n, x, y in zip(status, old, new, strict=True):
        if n == 1:
            assert y <= x
        else:
            assert x <= y
        if x != y:
            out[COUNTS[n]] += 1
            out[TYPES[n]] += abs(y - x)
    out["qualified"] = status.count(3)
    out["split_survivors"] = int(3 in status and 2 in status)
    matches(out["removed"], sum(out[t] for t in TYPES if t != "removed"))
    return out


def audit():
    meta = obj(PATH / "inputs.json")
    assert meta["design"] == sha(BASE / "protocol/CREDIT_DIRECTION_zh.md")
    assert all(sha(ROOT / f) == h for f, h in meta["files"].items())
    saved = obj(PATH / "analysis.json")
    assert saved["source"] == sha(PATH / "inputs.json") and saved["summary"] == sha(
        PATH / "summary.csv"
    )
    assert meta["masks"] == sha(PATH / "masks.csv")
    for seq in product(range(4), repeat=4):
        account(seq)
    groups = rows(PATH / "masks.csv")
    assert len(groups) == 22400
    masks = {(r["model"], r["step"], r["group"]): r for r in groups}
    assert len(masks) == len(groups)
    for cells in ("AS", "RT", "WUM"):
        c = {r["program"]: r for r in rows(ROOT / "comparisons" / cells / "checks.csv")}
        s = {
            r["program"]: set(r["small"]) <= {"P"}
            for r in rows(ROOT / "train-small/comparisons" / cells / "checks.csv")
        }
        for t in rows(ROOT / "comparisons" / cells / "answers.csv"):
            g = masks[t["model"], t["step"], t["group"]]
            i = int(t["slot"])
            assert t["kind"] == g["kind"]
            assert all(t[f] == g[f][i] for f in ("shown", "joint"))
            if not int(t["joint"]):
                assert g["original"][i] == g["tested"][i] == "0"
                continue
            h = t["program"]
            strict = set(c[h]["extra"] + c[h]["public"]) == {"P"}
            assert int(g["original"][i]) == strict
            assert int(g["tested"][i]) == int(strict and s[h])
    accum = defaultdict(Counter)
    for r in groups:
        for criterion in ("all", "original", "screened"):
            if criterion == "screened" and int(r["risk"]):
                continue
            f = "original" if criterion == "original" else "tested"
            seq = tuple(
                int(w) + int(b) + int(y)
                for w, b, y in zip(r["shown"], r["joint"], r[f], strict=True)
            )
            for kind in (r["kind"], "all"):
                a = accum[r["model"], criterion, kind]
                a.update(account(seq))
                a["groups"] += 1
    result = {}
    for r in rows(PATH / "summary.csv"):
        a = accum[r["model"], r["criterion"], r["kind"]]
        for f in ("groups", *TYPES, *COUNTS, "qualified", "split_survivors"):
            matches(a[f], r[f])
        if a["removed"]:
            for f in ("verified", "other_survivor", "relief"):
                matches(100 * a[f] / a["removed"], r[f + "_pct"])
        if a["verified"] + a["other_survivor"]:
            pct = 100 * a["verified"] / (a["verified"] + a["other_survivor"])
            matches(pct, r["verified_survivor_pct"])
        if r["criterion"] == r["kind"] == "all":
            result[r["model"]] = [
                a["raised_verified"],
                a["raised_other"],
                round(pct, 3),
            ]
    assert result["S"] == [181, 417, 28.153]
    return result


def local():
    info = obj(PATH / "local.json")
    assert info["source"] == sha(PATH / "analysis.json")
    assert all(sha(PATH / f) == h for f, h in info["files"].items())
    samples = rows(PATH / "local.csv")
    masks = {
        (r["step"], r["id"], r["show"]): r
        for r in rows(PATH / "masks.csv")
        if r["model"] == "S" and r["kind"] in ("gained", "reordered", "same")
    }
    count = {}
    for f in ("original", "tested"):
        count[f] = sum(
            0 < r[f].count("1") < r["joint"].count("1") for r in masks.values()
        )
    assert len(samples) == 2 * sum(count.values())
    for r in samples:
        x = masks[r["step"], r["id"], r["show"]]
        assert (r["kind"], r["risk"]) == (x["kind"], x["risk"])
        assert int(r["valid"]) == x[r["metric"]].count("1") and int(r["other"]) == x[
            "joint"
        ].count("1") - int(r["valid"])
        for a in ("before", "W", "U", "M", "S"):
            matches(float(r[a + "_valid"]) - float(r[a + "_other"]), r[a + "_gap"])
        for k in r:
            if "-" in k:
                pair, field = k.split("_")
                a, b = pair.split("-")
                matches(float(r[a + "_" + field]) - float(r[b + "_" + field]), r[k])
    for r in rows(PATH / "local-summary.csv"):
        f = r["effect"]
        g = [
            q
            for q in samples
            if q["temperature"] == r["temperature"]
            and q["metric"]
            == ("original" if r["criterion"] == "original" else "tested")
            and (r["criterion"] != "screened" or q["risk"] == "0")
            and (
                r["kind"] in ("all", q["kind"])
                or (r["kind"] == "changed" and q["kind"] != "same")
            )
        ]
        assert len(g) == int(r["visits"])
        values = [
            mean(float(v[f]) for v in items) for items in group(g, "step").values()
        ]
        assert len(values) == int(r["steps"])
        matches(mean(values), r["avg"])
        matches(median(values), r["median"])
        matches(mean(float(q[f]) for q in g), r["per_visit"])
    return count
