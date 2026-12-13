"""For the most-disagreeing instances: in the largest group of identical patches, which tests failed in the
unresolved evaluations (from each submission's own report.json), and does the verdict track submission date?

Usage: python3 -I flaky_detail.py <packed/report dir> <tables_dir> [top_k]
Writes tables/flaky_detail.csv
"""
import collections
import json
import re
import sys
from pathlib import Path

import pandas as pd

RP, T = Path(sys.argv[1]), Path(sys.argv[2])
K = int(sys.argv[3]) if len(sys.argv) > 3 else 12
P = pd.read_csv(T / "patch_index.csv")
F = pd.read_csv(T / "flaky_instances.csv", index_col=0)
top = list(F.index[:K])
need = P[P.instance_id.isin(top) & ~P["sub"].str.contains("gemini-3-pro-high")]  # per-instance file of that sub is broken (all False)
reports = {}
for sub in need["sub"].unique():
    f = RP / f"{sub}.jsonl"
    if not f.exists():
        continue
    for line in f.read_text().splitlines():
        r = json.loads(line)
        m = re.search(r"/logs/([^/]+)/report\.json$", r["key"])
        if m and m.group(1) in top:
            reports[(sub, m.group(1))] = r["report"]
out = []
for iid in top:
    df = need[(need.instance_id == iid) & need.resolved.notna()]
    if df.empty:
        continue
    hx = df.groupby("h_exact").size().sort_values(ascending=False).index[0]
    g = df[df.h_exact == hx].copy()
    g["date"] = g["sub"].str[:8]
    fails = collections.Counter()
    for r in g.itertuples():
        rep = reports.get((r.sub, iid)) or {}
        if r.resolved == 0:
            for t in (rep.get("FAIL_TO_PASS_fail") or []) + (rep.get("PASS_TO_PASS_fail") or []):
                fails[t] += 1
    g = g.sort_values("date")
    seq = "".join(str(int(v)) for v in g.resolved)
    out.append({"instance_id": iid, "group_size": len(g), "n_resolved": int(g.resolved.sum()),
                "verdicts_by_date": seq, "first": g.date.iloc[0], "last": g.date.iloc[-1],
                "failing_tests_in_unresolved": "; ".join(f"{t} x{c}" for t, c in fails.most_common(4))})
O = pd.DataFrame(out)
O.to_csv(T / "flaky_detail.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 140)
print(O.to_string(index=False))
