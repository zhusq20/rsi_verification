"""sympy__sympy-18763: does the verdict depend on whether the patch wraps Subs unconditionally (as the gold patch and
the test require) or parenthesizes by precedence (what the issue asks: only '-x+y' needs parentheses)?

Usage: python3 -I case_sympy18763.py <packed/patch dir> <tables_dir>
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

PK, T = Path(sys.argv[1]), Path(sys.argv[2])
M = pd.read_csv(T / "matrix.csv", index_col=0)
S = pd.read_csv(T / "instance_stats.csv").set_index("instance_id")
score = M.sum(axis=1)
rows = []
for f in sorted(PK.glob("*.jsonl")):
    sub = f.stem
    if sub not in M.index or "gemini-3-pro-high" in sub:
        continue
    for line in f.read_text().splitlines():
        r = json.loads(line)
        if "/sympy__sympy-18763/" not in r["key"] or not r["text"]:
            continue
        added = "\n".join(l for l in r["text"].splitlines() if l.startswith("+") and not l.startswith("+++"))
        if "parenthesize(" in added or "precedence" in added.lower() or "_needs_" in added:
            kind = "conditional (precedence)"
        elif re.search(r"\\left\(|\\\\left\(", added):
            kind = "unconditional wrap"
        else:
            kind = "other"
        rows.append({"sub": sub, "kind": kind, "resolved": int(M.loc[sub, "sympy__sympy-18763"]),
                     "sub_score": int(score[sub])})
D = pd.DataFrame(rows)
print(D.groupby("kind").agg(n=("sub", "size"), resolved=("resolved", "sum"), mean_sub_score=("sub_score", "mean")))
top = score.sort_values(ascending=False).index[:30]
print("\nTop-30 systems:")
print(D[D["sub"].isin(top)].groupby("kind").agg(n=("sub", "size"), resolved=("resolved", "sum")))
print("\ninstance stats:", S.loc["sympy__sympy-18763"].to_dict())
D.to_csv(T / "case_sympy18763.csv", index=False)
