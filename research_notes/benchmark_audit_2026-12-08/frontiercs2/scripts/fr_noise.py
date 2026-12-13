"""Evaluation noise and run selection from FrontierCS 2 formal-results.json (read-only).
usage: python3 -I fr_noise.py <formal-results.json> <out_dir>
A. The human reference is re-measured inside every run (paper App. D step 4). Its final score across the
   runs of one task = repeated evaluations of identical code. Report per-task spread -> ref_spread.csv.
B. Repeat runs: other_runs with relation same_formal_evaluation and a verdict = earlier/later attempts of the same
   candidate on the same task. Compare with the accepted run -> repeats.csv; agreement of verdicts.
"""
import json, sys, collections, statistics as st, csv, os

d = json.load(open(sys.argv[1]))
out = sys.argv[2]
R = d["runs"]

# ---------- A ----------
print("== A. reference score measured per run ==")
by = collections.defaultdict(list)
for r in R:
    if (r["reference_score"] or 0) > 0 and r["score"] is not None:  # 0 = reference not measured (candidate failed)
        by[r["task"]].append(r)
rows = []
for t, v in sorted(by.items()):
    refs = [r["reference_score"] for r in v]
    med = st.median(refs)
    sd = st.pstdev(refs) if len(refs) > 1 else 0.0
    # margins of runs relative to their own reference vs to the median reference
    flips = 0
    for r in v:
        a = r["score"] > r["reference_score"]
        b = r["score"] > med
        flips += a != b
    rows.append(dict(task=t, n=len(refs), ref_min=round(min(refs), 4), ref_med=round(med, 4), ref_max=round(max(refs), 4),
                     ref_sd=round(sd, 4), ref_range=round(max(refs) - min(refs), 4), n_distinct=len(set(round(x, 9) for x in refs)),
                     score_sd=round(st.pstdev([r["score"] for r in v]), 3),
                     above_ref_flips_vs_median=flips))
with open(os.path.join(out, "ref_spread.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
for x in sorted(rows, key=lambda x: -x["ref_range"]):
    print(x)

# ---------- B ----------
print("\n== B. repeat runs of the same candidate on the same task ==")
acc = {r["record_id"]: r for r in R}
oth = collections.defaultdict(list)
for o in d["other_runs"]:
    oth[o["record_id"]].append(o)
rel = collections.Counter(o["relation"] for o in d["other_runs"])
print(rel)
rep_rows = []
for rid, os_ in oth.items():
    a = acc[rid]
    for o in os_:
        rep_rows.append(dict(record_id=rid, relation=o["relation"], other_run=o["run_id"], other_created=o["created_at"],
                             other_state=o["platform_state"], other_verdict=o["verdict"], other_score=o["score"],
                             acc_run=a["run_id"], acc_created=a["created_at"], acc_state=a["platform_state"],
                             acc_verdict=a["verdict"], acc_score=a["score"], disposition=o["disposition"]))
with open(os.path.join(out, "repeats.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rep_rows[0]))
    w.writeheader(); w.writerows(rep_rows)

for relation in ["same_formal_evaluation", "superseded_by_rerun_on_revised_task", "other_evaluation"]:
    sub = [x for x in rep_rows if x["relation"] == relation and x["other_verdict"] in ("PASS", "FAIL") and x["acc_verdict"] in ("PASS", "FAIL")]
    ct = collections.Counter((x["acc_verdict"], x["other_verdict"]) for x in sub)
    later = sum(x["other_created"] > x["acc_created"] for x in sub)
    print(f"\n{relation}: pairs with both verdicts = {len(sub)}; (accepted, other) -> {dict(ct)}; other created after accepted: {later}")
    # one pair per record: does accepted beat the others?
    recs = collections.defaultdict(list)
    for x in sub:
        recs[x["record_id"]].append(x)
    n_rec = len(recs)
    acc_pass = sum(v[0]["acc_verdict"] == "PASS" for v in recs.values())
    oth_pass_any = sum(any(x["other_verdict"] == "PASS" for x in v) for v in recs.values())
    oth_pass_rate = sum(sum(x["other_verdict"] == "PASS" for x in v) / len(v) for v in recs.values())
    print(f"  records {n_rec}: accepted PASS {acc_pass}; mean PASS share among their other runs {oth_pass_rate:.1f}; any other PASS {oth_pass_any}")
    agree = sum(x["acc_verdict"] == x["other_verdict"] for x in sub)
    print(f"  verdict agreement accepted vs other: {agree}/{len(sub)} = {agree/max(1,len(sub)):.3f}")
    # completed same-evaluation others: states
    if relation == "same_formal_evaluation":
        st_ct = collections.Counter((x["other_state"], x["other_verdict"]) for x in rep_rows if x["relation"] == relation)
        print("  other states:", dict(st_ct))
        # accepted created after a completed other run with verdict?
        after = [x for x in sub if x["acc_created"] > x["other_created"]]
        before = [x for x in sub if x["acc_created"] <= x["other_created"]]
        print("  accepted later than other:", len(after), collections.Counter((x["acc_verdict"], x["other_verdict"]) for x in after))
        print("  accepted earlier/same than other:", len(before), collections.Counter((x["acc_verdict"], x["other_verdict"]) for x in before))
        print("  dispositions:", collections.Counter(x["disposition"][:40] for x in sub).most_common(8))
