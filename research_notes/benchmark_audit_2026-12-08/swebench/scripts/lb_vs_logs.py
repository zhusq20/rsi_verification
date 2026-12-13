"""Does each submission's leaderboard per-instance verdict follow from its own published logs (report.json)?

Usage: python3 -I lb_vs_logs.py <packed/report dir> <tables_dir>
Writes tables/lb_vs_logs.csv (per submission) and tables/lb_vs_logs_cases.csv (per disagreeing instance).
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

RP, T = Path(sys.argv[1]), Path(sys.argv[2])
M = pd.read_csv(T / "matrix.csv", index_col=0)
S = pd.read_csv(T / "submissions.csv").set_index("sub")
rows, cases = [], []
for f in sorted(RP.glob("*.jsonl")):
    sub = f.stem
    logs = {}
    for line in f.read_text().splitlines():
        r = json.loads(line)
        m = re.search(r"/logs/([^/]+)/report\.json$", r["key"])
        if not m or r["report"] is None:
            continue
        rep = r["report"]
        logs[m.group(1)] = rep
    n_log_res = sum(1 for v in logs.values() if v.get("resolved") is True)
    row = {"sub": sub, "n_logs": len(logs), "logs_resolved": n_log_res,
           "lb_resolved": int(M.loc[sub].sum()) if sub in M.index else None,
           "reported_pct": S.loc[sub, "reported_resolved_pct"] if sub in S.index else None}
    if sub in M.index:
        lb = M.loc[sub]
        a = [i for i, v in logs.items() if v.get("resolved") is True and lb.get(i, 0) == 0]
        b = [i for i, v in logs.items() if v.get("resolved") is not True and lb.get(i, 0) == 1]
        c = [i for i in lb[lb == 1].index if i not in logs]
        row.update({"log_res_lb_unres": len(a), "log_unres_lb_res": len(b), "lb_res_no_log": len(c)})
        for i in a:
            cases.append({"sub": sub, "instance_id": i, "kind": "log_resolved_but_lb_unresolved"})
        for i in b:
            v = logs[i]
            cases.append({"sub": sub, "instance_id": i, "kind": "log_unresolved_but_lb_resolved",
                          "f2p_fail": len(v.get("FAIL_TO_PASS_fail") or []), "p2p_fail": len(v.get("PASS_TO_PASS_fail") or []),
                          "applied": v.get("patch_successfully_applied")})
        for i in c:
            cases.append({"sub": sub, "instance_id": i, "kind": "lb_resolved_without_log"})
    rows.append(row)
R = pd.DataFrame(rows)
R["mismatch"] = R[["log_res_lb_unres", "log_unres_lb_res", "lb_res_no_log"]].fillna(0).sum(axis=1)
R.to_csv(T / "lb_vs_logs.csv", index=False)
pd.DataFrame(cases).to_csv(T / "lb_vs_logs_cases.csv", index=False)
pd.set_option("display.width", 250)
print("submissions with logs:", len(R), "| with any mismatch:", int((R.mismatch > 0).sum()))
print(R[R.mismatch > 0].sort_values("mismatch", ascending=False).to_string(index=False))
