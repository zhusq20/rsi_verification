"""Item statistics on the submissions x instances resolved matrix.

Usage: python3 -I matrix_stats.py <tables_dir>
Reads tables/matrix.csv, tables/submissions.csv. Writes tables/instance_stats.csv and prints a summary.
Excludes submissions whose per-instance file is known broken (see EXCLUDE).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

T = Path(sys.argv[1])
EXCLUDE = {
    # per_instance_details.json says 0/500 resolved; logs say 353; metadata says 69.6%
    "20260226_mini-v2.0.0_gemini-3-pro-high",
    # per_instance_details covers only 98 logs (51 resolved); metadata says 52.8%
    "20250720_mini-v0.0.0-claude-3-7-sonnet-20250219",
}
M = pd.read_csv(T / "matrix.csv", index_col=0)
M = M.loc[[s for s in M.index if s not in EXCLUDE]]
n_sub = len(M)
score = M.sum(axis=1)
solve = M.sum(axis=0)
print(f"{n_sub} submissions x {M.shape[1]} instances")
print("instances solved by 0 subs:", int((solve == 0).sum()), "| by 1-2:", int(((solve >= 1) & (solve <= 2)).sum()),
      "| by all:", int((solve == n_sub).sum()), "| by >=95%:", int((solve >= 0.95 * n_sub).sum()))

# discrimination: correlation of instance outcome with leave-one-out submission score
rows = []
for iid in M.columns:
    y = M[iid].values
    loo = score.values - y
    if y.std() == 0:
        r = np.nan
    else:
        r = np.corrcoef(y, loo)[0, 1]
    # strongest 20 vs weakest-half solve rates
    order = np.argsort(-loo)
    top = y[order[:20]].mean()
    rows.append({"instance_id": iid, "n_solved": int(y.sum()), "frac": y.mean(), "point_biserial_loo": r,
                 "top20_rate": top})
S = pd.DataFrame(rows)
# rank-only top-20 by recent date: also compute rate among the 30 strongest systems
top30 = score.sort_values(ascending=False).index[:30]
S["top30_rate"] = M.loc[top30].mean(axis=0).values
S.to_csv(T / "instance_stats.csv", index=False)
print("instances with negative discrimination (r<0):", int((S.point_biserial_loo < 0).sum()),
      "| r<0.1:", int((S.point_biserial_loo < 0.1).sum()))
print(S.sort_values("point_biserial_loo").head(15).to_string(index=False))
print("\ninstances unsolved by all top-30 systems:", int((S.top30_rate == 0).sum()),
      " of which solved by >=1 weaker sub:", int(((S.top30_rate == 0) & (S.n_solved > 0)).sum()))
print(S[(S.top30_rate == 0) & (S.n_solved > 0)].sort_values("n_solved", ascending=False).head(15).to_string(index=False))
