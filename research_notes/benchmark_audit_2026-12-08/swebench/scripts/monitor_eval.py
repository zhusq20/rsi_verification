"""Score the SWE-bench maintainers' git-peek regex monitor (re-implemented in gitpeek_scan.py) against
trajectory evidence of future-commit exposure, and list history commands it does not flag.

Usage: python3 -I monitor_eval.py <tables_dir> <exp_raw_dir>
"""
import collections
import json
import re
import sys
from pathlib import Path

import pandas as pd

T, E = Path(sys.argv[1]), Path(sys.argv[2])
R = pd.read_csv(T / "gitpeek_runs.csv")
R["evid"] = (R.future_commit_seen > 0).astype(int)
R["flag"] = (R.official_flag > 0).astype(int)
# published reports (only exist for 21 July-August 2025 bash-only runs)
pub = {}
for f in (E / "evaluation" / "verified").glob("*/git_peek_suspicious_commits.md"):
    pub[f.parent.name] = set(re.findall(r"^## Instance: (\S+?)\.traj", f.read_text(), re.M))
R["published_flag"] = [int(i in pub[s]) if s in pub else None for s, i in zip(R["sub"], R.instance_id)]
rows = []
for sub, df in R.groupby("sub"):
    tp = int(((df.flag == 1) & (df.evid == 1)).sum())
    fp = int(((df.flag == 1) & (df.evid == 0)).sum())
    fn = int(((df.flag == 0) & (df.evid == 1)).sum())
    rows.append({"sub": sub, "n": len(df), "hist_any": int((df.hist_cmd > 0).sum()), "log_all": int((df.hist_log_all > 0).sum()),
                 "regex_flag": int(df.flag.sum()), "published_flag": df.published_flag.sum() if sub in pub else None,
                 "future_commit_evidence": int(df.evid.sum()), "gold_in_future_commit": int(df.gold_in_future_commit.sum()),
                 "evidence_and_resolved": int(((df.evid == 1) & (df.resolved == 1)).sum()),
                 "tp": tp, "fp": fp, "fn": fn, "image_git_dir_date_mode": df.git_dir_date.dropna().mode().iloc[0] if df.git_dir_date.notna().any() else ""})
O = pd.DataFrame(rows)
O.to_csv(T / "monitor_eval.csv", index=False)
pd.set_option("display.width", 250)
print(O.to_string(index=False))
tp, fp, fn = O.tp.sum(), O.fp.sum(), O.fn.sum()
print(f"\npooled: flagged={tp+fp}, evidence={tp+fn}, TP={tp}, FP={fp}, FN={fn}, precision={tp/(tp+fp):.3f}, recall={tp/(tp+fn):.3f}")
# history commands the regex never flags (whole trajectory had hist but no official flag)
H = [json.loads(l) for l in open(T / "gitpeek_hits.jsonl")]
miss = R[(R.hist_cmd > 0) & (R.flag == 0)]
print("trajectories with a history command but no regex flag:", len(miss))
forms = collections.Counter()
for r in H:
    if r["kind"] == "future_commit" and not r.get("official"):
        pass
for r in R[(R.evid == 1) & (R.flag == 0)].itertuples():
    print("  missed evidence:", r.sub, r.instance_id)
