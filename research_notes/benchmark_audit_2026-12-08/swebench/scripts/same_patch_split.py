"""Split verdict disagreements on byte-identical patches into submission-level vs instance-level causes.

Usage: python3 -I same_patch_split.py <tables_dir> <exp_raw_dir>
Reads tables/patch_index.csv and the submissions' results.json (no_logs / error lists, where present).
For each (instance, h_exact) group with >=3 evaluations:
  majority verdict, minority evaluations, and whether a minority 'unresolved' sits in the
  submission's no_logs / error lists (infrastructure) or not.
Writes tables/same_patch_minority.csv and tables/flaky_instances.csv; prints per-submission and per-instance tallies.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

T, E = Path(sys.argv[1]), Path(sys.argv[2])
P = pd.read_csv(T / "patch_index.csv")
P = P[(P.h_exact.notna()) & (P.h_exact != "") & P.resolved.notna()]

# infra categories from results.json
infra = {}
for d in (E / "evaluation" / "verified").iterdir():
    rj = d / "results" / "results.json"
    if rj.exists():
        r = json.loads(rj.read_text())
        s = set()
        for k in ("no_logs", "no_generation", "error", "test_errored", "test_timeout", "install_fail", "reset_failed",
                  "no_apply"):
            s |= set(r.get(k, []) or [])
        infra[d.name] = s

g = P.groupby(["instance_id", "h_exact"])
rows = []
for (iid, hx), df in g:
    n = len(df)
    if n < 3:
        continue
    k = int(df.resolved.sum())
    if k == 0 or k == n:
        continue
    maj = 1 if k * 2 > n else 0
    for r in df.itertuples():
        if r.resolved != maj:
            rows.append({"instance_id": iid, "h_exact": hx, "n": n, "n_res": k, "majority": maj, "sub": r.sub,
                         "minority_verdict": int(r.resolved),
                         "in_infra_list": int(iid in infra.get(r.sub, set()))})
Mn = pd.DataFrame(rows)
Mn.to_csv(T / "same_patch_minority.csv", index=False)
print("groups n>=3 with mixed verdicts:", Mn.groupby(["instance_id", "h_exact"]).ngroups,
      "| minority evaluations:", len(Mn), "| of which minority=unresolved:", int((Mn.minority_verdict == 0).sum()),
      "| minority=resolved:", int((Mn.minority_verdict == 1).sum()))
print("minority-unresolved in the sub's no_logs/error lists:", int(Mn[Mn.minority_verdict == 0].in_infra_list.sum()))

# per-submission: how often a submission is the odd one out
ps = Mn.groupby("sub").agg(odd=("instance_id", "size"), odd_unres=("minority_verdict", lambda x: (x == 0).sum()),
                           odd_infra=("in_infra_list", "sum"))
tot = P.groupby("sub").size().rename("n_patches")
ps = ps.join(tot).sort_values("odd", ascending=False)
ps["odd_rate"] = ps.odd / ps.n_patches
print("\nsubmissions most often the odd one out:\n", ps.head(15).to_string())

# per-instance flakiness: among groups with n>=3, disagreement rate per instance, excluding the top odd submissions
bad_subs = set(ps[ps.odd_rate > 0.02].index)
print("\nsubmissions with odd_rate > 2% (treated as submission-level eval problems):", len(bad_subs))
Q = P[~P["sub"].isin(bad_subs)]
gi = Q.groupby(["instance_id", "h_exact"]).agg(n=("sub", "size"), k=("resolved", "sum")).reset_index()
gi = gi[gi.n >= 2]
gi["pairs"] = gi.n * (gi.n - 1) / 2
gi["dis"] = gi.k * (gi.n - gi.k)
inst = gi.groupby("instance_id").agg(groups=("n", "size"), evals=("n", "sum"), pairs=("pairs", "sum"), dis=("dis", "sum"),
                                     mixed_groups=("dis", lambda x: (x > 0).sum()))
inst["dis_rate"] = inst.dis / inst.pairs
inst = inst.sort_values(["dis", "dis_rate"], ascending=False)
inst.to_csv(T / "flaky_instances.csv")
tp, td = inst.pairs.sum(), inst.dis.sum()
print(f"\nafter excluding those subs: pairs of evaluations of identical patches = {int(tp)}, disagreeing = {int(td)} "
      f"({td/tp:.3%}); instances with any disagreement: {int((inst.dis > 0).sum())} of {len(inst)}")
print(inst.head(25).to_string())
# concentration: share of disagreeing pairs from top-k instances
cs = inst.dis.sort_values(ascending=False).cumsum() / td
for kk in (1, 3, 5, 10, 20):
    print(f"  top {kk} instances hold {cs.iloc[kk-1]:.1%} of disagreeing pairs")
