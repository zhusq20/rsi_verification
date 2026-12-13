"""Does the per-run reference measurement drift between evaluation periods? (formal-results.json, read-only)
usage: python3 -I ref_drift.py <formal-results.json> <out.csv>
Splits each task's accepted runs into created before 2026-11-01 (early) and from 2026-11-01 (late); compares the
median reference score measured inside the runs and the pass rate. Excludes reference_score 0 (not measured) and
tasks whose reference is a fixed constant.
"""
import json, sys, csv, statistics as st, collections
d = json.load(open(sys.argv[1]))
by = collections.defaultdict(list)
for r in d["runs"]:
    by[r["task"]].append(r)
rows = []
for t, v in sorted(by.items()):
    ok = [r for r in v if (r["reference_score"] or 0) > 0]
    if len(set(round(r["reference_score"], 6) for r in ok)) <= 2:
        continue
    e = [r for r in ok if r["created_at"] < "2026-11-01"]
    l = [r for r in ok if r["created_at"] >= "2026-11-01"]
    if len(e) < 3 or len(l) < 3:
        continue
    me, ml = st.median(r["reference_score"] for r in e), st.median(r["reference_score"] for r in l)
    pe = sum(r["verdict"] == "PASS" for r in v if r["created_at"] < "2026-11-01") / sum(1 for r in v if r["created_at"] < "2026-11-01")
    pl = sum(r["verdict"] == "PASS" for r in v if r["created_at"] >= "2026-11-01") / sum(1 for r in v if r["created_at"] >= "2026-11-01")
    # Mann-Whitney style: fraction of (early, late) pairs with early ref > late ref
    gt = sum((a["reference_score"] > b["reference_score"]) for a in e for b in l) / (len(e) * len(l))
    rows.append(dict(task=t, n_early=len(e), n_late=len(l), ref_median_early=round(me, 3), ref_median_late=round(ml, 3),
                     rel_change_pct=round(100 * (ml - me) / me, 1), P_early_gt_late=round(gt, 3),
                     pass_rate_early=round(pe, 3), pass_rate_late=round(pl, 3)))
with open(sys.argv[2], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in sorted(rows, key=lambda r: r["rel_change_pct"]):
    print(r)
