"""Compare verdicts across the several sb-cli reports a submission ships in trajs/sb-cli-reports/.

Usage: python3 -I sbcli_rerun.py <packed/sbcli dir> <tables_dir>
For each submission and each pair of reports, over instances completed in both:
  n_common, n_disagree (resolved in one, unresolved in the other), and the ids.
Also compares the union of reports with the leaderboard matrix row.
Writes tables/sbcli_pairs.csv and tables/sbcli_disagreements.csv.
"""
import itertools
import json
import sys
from pathlib import Path

import pandas as pd

P, T = Path(sys.argv[1]), Path(sys.argv[2])
M = pd.read_csv(T / "matrix.csv", index_col=0)
pairs, dis = [], []
for f in sorted(P.glob("*.jsonl")):
    sub = f.stem
    reps = {}
    for line in f.read_text().splitlines():
        r = json.loads(line)
        name = r["key"].split("/")[-1].replace("swe-bench_verified__test__", "").replace(".json", "")
        if "/logs/trajs/" in r["key"]:
            continue  # duplicate copy
        d = json.loads(r["text"])
        reps[name] = {"res": set(d.get("resolved_ids", [])), "unres": set(d.get("unresolved_ids", [])),
                      "err": set(d.get("error_ids", [])), "n_sub": len(d.get("submitted_ids", []))}
    for a, b in itertools.combinations(sorted(reps), 2):
        A, B = reps[a], reps[b]
        ca, cb = A["res"] | A["unres"], B["res"] | B["unres"]
        common = ca & cb
        d1 = sorted((A["res"] & B["unres"]))
        d2 = sorted((A["unres"] & B["res"]))
        pairs.append({"sub": sub, "rep_a": a, "rep_b": b, "n_a": len(ca), "n_b": len(cb), "n_common": len(common),
                      "res_a_unres_b": len(d1), "unres_a_res_b": len(d2)})
        for i in d1:
            dis.append({"sub": sub, "instance_id": i, "resolved_in": a, "unresolved_in": b})
        for i in d2:
            dis.append({"sub": sub, "instance_id": i, "resolved_in": b, "unresolved_in": a})
    if sub in M.index:
        row = M.loc[sub]
        lb = set(row[row == 1].index)
        for name, R in reps.items():
            c = R["res"] | R["unres"]
            pairs.append({"sub": sub, "rep_a": name, "rep_b": "LEADERBOARD", "n_a": len(c), "n_b": 500,
                          "n_common": len(c), "res_a_unres_b": len(R["res"] - lb), "unres_a_res_b": len(R["unres"] & lb)})
PP = pd.DataFrame(pairs)
PP.to_csv(T / "sbcli_pairs.csv", index=False)
DD = pd.DataFrame(dis)
DD.to_csv(T / "sbcli_disagreements.csv", index=False)
pd.set_option("display.width", 250)
print(PP[PP.n_common > 0].to_string(index=False))
inter = PP[(PP.rep_b != "LEADERBOARD") & (PP.n_common > 0)]
print("\nreport pairs with overlap:", len(inter), "| instance-evaluations compared:", int(inter.n_common.sum()),
      "| disagreements:", int((inter.res_a_unres_b + inter.unres_a_res_b).sum()))
if len(DD):
    print(DD.instance_id.value_counts().head(30).to_string())
