"""Do the instance-level problem signals found by independent checks overlap beyond chance?

Signals (sets of instance ids, out of 500):
  FLAKY    identical patches got different verdicts across submissions (flaky_instances.csv, dis > 0)
  LBLOG    a submission's leaderboard verdict disagrees with its own report.json (lb_vs_logs_cases.csv)
  UTBOOST  UTBoost (ACL 2025) found the tests insufficient (assets/useful_scripts/augTest.json)
  LOWDISC  instance outcome barely tracks system strength: point-biserial r < 0.1 with leave-one-out score
  NOGOLDF  >= 25% of resolved patches (and >= 3) never touch a gold-patched file

Usage: python3 -I instance_signals.py <tables_dir> <utboost augTest.json>
Writes tables/instance_signals.csv and tables/signal_overlap.csv.
"""
import itertools
import json
import sys
from pathlib import Path

import pandas as pd
from math import comb


def hyper_sf(k, N, K, n):
    """P(X >= k) for X ~ Hypergeometric(population N, K successes, n draws)."""
    tot = comb(N, n)
    return sum(comb(K, i) * comb(N - K, n - i) for i in range(max(k, 0), min(K, n) + 1)) / tot

T, UT = Path(sys.argv[1]), Path(sys.argv[2])
S = pd.read_csv(T / "instance_stats.csv").set_index("instance_id")
N = len(S)
F = pd.read_csv(T / "flaky_instances.csv", index_col=0)
C = pd.read_csv(T / "lb_vs_logs_cases.csv")
C = C[~C["sub"].str.contains("gemini-3-pro-high")]
P = pd.read_csv(T / "patch_index.csv")
P = P[~P["sub"].str.contains("gemini-3-pro-high")]
R = P[P.resolved == 1]
g = R.groupby("instance_id").agg(n_res=("sub", "size"), no_gold=("touches_gold_file", lambda x: (x == 0).sum()))
g["no_gold_frac"] = g.no_gold / g.n_res

sets = {
    "FLAKY": set(F[F.dis > 0].index),
    "LBLOG": set(C.instance_id),
    "UTBOOST": set(json.loads(UT.read_text())) & set(S.index),
    "LOWDISC": set(S[S.point_biserial_loo < 0.1].index),
    "NOGOLDF": set(g[(g.no_gold_frac >= 0.25) & (g.no_gold >= 3)].index),
}
for k, v in sets.items():
    print(f"{k}: {len(v)}")
rows = []
for a, b in itertools.combinations(sets, 2):
    A, B = sets[a], sets[b]
    k = len(A & B)
    exp = len(A) * len(B) / N
    p = hyper_sf(k, N, len(A), len(B))  # P(overlap >= k)
    rows.append({"a": a, "b": b, "n_a": len(A), "n_b": len(B), "overlap": k, "expected": round(exp, 2),
                 "lift": round(k / exp, 2) if exp else None, "p_hypergeom_ge": p, "ids": " ".join(sorted(A & B))})
O = pd.DataFrame(rows)
O.to_csv(T / "signal_overlap.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 120)
print(O.to_string(index=False))
out = pd.DataFrame({k: [int(i in v) for i in S.index] for k, v in sets.items()}, index=S.index)
out = out.join(g)
out.to_csv(T / "instance_signals.csv")
