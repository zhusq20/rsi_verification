"""Run-to-run reproducibility from repeat runs in FrontierCS 2 formal-results.json (read-only).
usage: python3 -I fr_repeats.py <formal-results.json> <out_dir>
Uses other_runs with relation == same_formal_evaluation (same candidate, same task, same formal evaluation; not
accepted; no trace) that ended with a PASS/FAIL verdict, paired with the accepted run.
Outputs:
  - per model: n repeat pairs, verdict agreement, kappa; pass rate (accepted) vs pass rate if the earliest completed
    run had been accepted instead -> repeat_by_model.csv
  - per pair score differences (abs) -> repeat_pairs.csv
  - bootstrap CI for agreement and kappa over records
"""
import json, sys, collections, csv, os, random, statistics as st

d = json.load(open(sys.argv[1]))
out = sys.argv[2]
R = {r["record_id"]: r for r in d["runs"]}
names = {m["model_id"]: m["candidate_name"] for m in d["models"]}
oth = collections.defaultdict(list)
for o in d["other_runs"]:
    if o["relation"] == "same_formal_evaluation" and o["verdict"] in ("PASS", "FAIL"):
        oth[o["record_id"]].append(o)

pairs = []
for rid, os_ in oth.items():
    a = R[rid]
    if a["verdict"] not in ("PASS", "FAIL"):
        continue
    for o in os_:
        pairs.append(dict(record_id=rid, task=a["task"], model=a["model_id"], acc_run=a["run_id"], acc_created=a["created_at"],
                          acc_verdict=a["verdict"], acc_score=a["score"], acc_ref=a["reference_score"],
                          acc_source=a["result_source"][:60],
                          oth_run=o["run_id"], oth_created=o["created_at"], oth_state=o["platform_state"],
                          oth_verdict=o["verdict"], oth_score=o["score"]))
with open(os.path.join(out, "repeat_pairs.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(pairs[0]))
    w.writeheader(); w.writerows(pairs)


def kappa(pp, pf, fp, ff):
    n = pp + pf + fp + ff
    if n == 0:
        return float("nan")
    po = (pp + ff) / n
    pa = (pp + pf) / n; pb = (pp + fp) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def stats(prs):
    pp = sum(x["acc_verdict"] == "PASS" and x["oth_verdict"] == "PASS" for x in prs)
    pf = sum(x["acc_verdict"] == "PASS" and x["oth_verdict"] == "FAIL" for x in prs)
    fp = sum(x["acc_verdict"] == "FAIL" and x["oth_verdict"] == "PASS" for x in prs)
    ff = sum(x["acc_verdict"] == "FAIL" and x["oth_verdict"] == "FAIL" for x in prs)
    return pp, pf, fp, ff


# one pair per record (earliest completed other run) to avoid overweighting records with many repeats
first = {}
for x in sorted(pairs, key=lambda x: x["oth_created"]):
    first.setdefault(x["record_id"], x)
P1 = list(first.values())
pp, pf, fp, ff = stats(P1)
n = len(P1)
print(f"records with >=1 completed repeat: {n}; (acc,other) PP={pp} PF={pf} FP={fp} FF={ff}; "
      f"agreement={(pp+ff)/n:.3f} kappa={kappa(pp,pf,fp,ff):.3f}")
random.seed(0)
ags, ks = [], []
keys = list(P1)
for _ in range(2000):
    s = [random.choice(keys) for _ in keys]
    a = stats(s)
    ags.append((a[0] + a[3]) / len(s)); ks.append(kappa(*a))
ags.sort(); ks.sort()
print(f"  bootstrap 95% CI agreement [{ags[50]:.3f},{ags[1949]:.3f}]  kappa [{ks[50]:.3f},{ks[1949]:.3f}]")
# McNemar-style: is accepted more often PASS than repeat?
print(f"  discordant: accepted PASS/other FAIL = {pf}, accepted FAIL/other PASS = {fp}")

# score differences for pairs with both scores
diffs = [(x["acc_score"] - x["oth_score"]) for x in P1 if x["acc_score"] is not None and x["oth_score"] is not None]
print(f"  score pairs {len(diffs)}: median |diff| {st.median([abs(v) for v in diffs]):.2f}, mean diff (acc-oth) {st.mean(diffs):+.2f}")

rows = []
by_m = collections.defaultdict(list)
for x in P1:
    by_m[x["model"]].append(x)
allruns = collections.defaultdict(list)
for r in R.values():
    allruns[r["model_id"]].append(r)
for m, v in sorted(by_m.items(), key=lambda kv: -len(kv[1])):
    s = stats(v)
    acc_pass = sum(r["verdict"] == "PASS" for r in allruns[m])
    alt_pass = acc_pass - s[1] + s[2]  # replace accepted verdict by earliest completed repeat where one exists
    rows.append(dict(model=m, name=names[m], records_with_repeat=len(v), PP=s[0], PF=s[1], FP=s[2], FF=s[3],
                     agreement=round((s[0] + s[3]) / len(v), 3), kappa=round(kappa(*s), 3),
                     pass_accepted=acc_pass, pass_if_earliest_repeat=alt_pass, n_tasks=len(allruns[m]),
                     first_repeat_created=min(x["oth_created"] for x in v)[:10],
                     last_repeat_created=max(x["oth_created"] for x in v)[:10]))
with open(os.path.join(out, "repeat_by_model.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
for r in rows:
    print(r)

by_t = collections.defaultdict(list)
for x in P1:
    by_t[x["task"]].append(x)
print("\nper task (records with repeat, agreement):")
for t, v in sorted(by_t.items(), key=lambda kv: -len(kv[1])):
    s = stats(v)
    print(f"  {t:40s} n={len(v):2d} PP={s[0]} PF={s[1]} FP={s[2]} FF={s[3]}")

# ---- split: accepted run started in a per-task batch (>=3 models share the minute) vs individually ----
print("\n== split by whether the accepted run was part of a per-task batch rerun ==")
batch = collections.Counter((r["task"], r["created_at"][:16]) for r in R.values())
for label, cond in [("batch(>=3 models same task+minute)", lambda x: batch[(x["task"], x["acc_created"][:16])] >= 3),
                    ("individual", lambda x: batch[(x["task"], x["acc_created"][:16])] < 3)]:
    sub = [x for x in P1 if cond(x)]
    s = stats(sub)
    n = len(sub)
    if n:
        print(f"  {label}: n={n} PP={s[0]} PF={s[1]} FP={s[2]} FF={s[3]} agreement={(s[0]+s[3])/n:.3f} kappa={kappa(*s):.3f}")
        # same-scale check: score ratio within 10%
        close = [x for x in sub if x["acc_score"] and x["oth_score"] and abs(x["acc_score"] - x["oth_score"]) <= 0.1 * max(x["acc_score"], x["oth_score"])]
        s2 = stats(close)
        if close:
            print(f"     of which scores within 10%: n={len(close)} PP={s2[0]} PF={s2[1]} FP={s2[2]} FF={s2[3]} agreement={(s2[0]+s2[3])/len(close):.3f}")
