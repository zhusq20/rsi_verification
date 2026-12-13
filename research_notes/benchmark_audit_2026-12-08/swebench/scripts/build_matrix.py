"""Build the submissions x instances resolved matrix for SWE-bench Verified.

Reads (data only, nothing executed):
  <exp>/evaluation/verified/<sub>/results/results.json   (list of resolved ids)
  <exp>/evaluation/verified/<sub>/per_instance_details.json (bash-only runs)
  <exp>/evaluation/verified/<sub>/metadata.yaml
  <hf>/verified.parquet  (the 500 instance ids)

Usage: python3 -I build_matrix.py <exp_raw_dir> <verified.parquet> <out_dir>
Writes: matrix.csv (rows=submissions, cols=instances, 1/0), submissions.csv
"""
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

exp, pq, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
ids = sorted(pd.read_parquet(pq, columns=["instance_id"])["instance_id"])
assert len(ids) == 500
idset = set(ids)

rows, meta = {}, []
for d in sorted((exp / "evaluation" / "verified").iterdir()):
    m = None
    for name in ("metadata.yaml", "metadata.yml"):
        if (d / name).exists():
            try:
                m = yaml.safe_load((d / name).read_text())
            except Exception as e:  # noqa
                m = {"_err": str(e)}
    info = (m or {}).get("info", {}) or {}
    tags = (m or {}).get("tags", {}) or {}
    src, res = None, None
    pid = d / "per_instance_details.json"
    rj = d / "results" / "results.json"
    if pid.exists():
        dd = json.loads(pid.read_text())
        res = {k for k, v in dd.items() if v.get("resolved")}
        n_listed = len(dd)
        src = "per_instance_details"
    elif rj.exists():
        dd = json.loads(rj.read_text())
        res = set(dd.get("resolved", []))
        n_listed = None
        src = "results.json"
    extra = (res - idset) if res is not None else set()
    meta.append({
        "sub": d.name,
        "src": src,
        "n_resolved": len(res & idset) if res is not None else None,
        "n_unknown_ids": len(extra),
        "n_listed": n_listed,
        "reported_resolved_pct": info.get("resolved"),
        "name": info.get("name"),
        "model": ",".join(tags.get("model", []) or []) if isinstance(tags.get("model"), list) else tags.get("model"),
        "org": tags.get("org"),
        "attempts": (tags.get("system") or {}).get("attempts") if isinstance(tags.get("system"), dict) else None,
        "checked": tags.get("checked"),
        "logs": ((m or {}).get("assets") or {}).get("logs"),
        "trajs": ((m or {}).get("assets") or {}).get("trajs"),
    })
    if res is not None:
        rows[d.name] = [1 if i in res else 0 for i in ids]

mat = pd.DataFrame.from_dict(rows, orient="index", columns=ids)
out.mkdir(parents=True, exist_ok=True)
mat.to_csv(out / "matrix.csv")
ms = pd.DataFrame(meta)
ms["pct_from_matrix"] = ms["n_resolved"] / 5.0
ms.to_csv(out / "submissions.csv", index=False)
print(mat.shape, "submissions with per-instance results")
print(ms[["src"]].value_counts(dropna=False))
bad = ms[(ms.reported_resolved_pct.notna()) & (ms.n_resolved.notna())]
bad = bad[(bad.reported_resolved_pct.astype(float) - bad.pct_from_matrix).abs() > 0.2]
print("reported % vs matrix % mismatches (>0.2pt):", len(bad))
print(bad[["sub", "reported_resolved_pct", "pct_from_matrix", "n_unknown_ids", "n_listed"]].to_string())
