"""Pairwise agreement between contamination-judge instances, split by who produced slot 1.

Usage: python3 -I slot_pairs.py <runs_verdicts.csv> <out_json>

Groups: 'mixed' = slot 1 is the earlier v1.1 verdict (no judge_model in its _meta, July-Aug 2026, GPT-5.4 era),
        slots 2-3 are GPT-5.6-Terra added later; 'terra' = all three inline GPT-5.6-Terra.
Per pair: Cohen kappa, co-flag lift P(both)/(P(X)P(Y)) and a within-benchmark permutation null for the co-flag count.
Also: in the all-Terra group, which slot casts the lone flag in 1-of-3 votes (exchangeability check, chi-square).
"""
import collections
import csv
import json
import math
import random
import sys

random.seed(1)


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def perm(x, y, strata, n=5000):
    obs = sum(a and b for a, b in zip(x, y))
    groups = collections.defaultdict(list)
    for i, s in enumerate(strata):
        groups[s].append(i)
    null = []
    for _ in range(n):
        yy = list(y)
        for idx in groups.values():
            vals = [y[i] for i in idx]
            random.shuffle(vals)
            for i, v in zip(idx, vals):
                yy[i] = v
        null.append(sum(a and b for a, b in zip(x, yy)))
    null.sort()
    p = (sum(c >= obs for c in null) + 1) / (n + 1)
    return obs, sum(null) / n, (null[int(0.025 * n)], null[int(0.975 * n)]), p


def main():
    rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["n_slots"] == "3"]
    out = {}
    for grp, sel in (("mixed", lambda r: r["s1_model"] == "unknown"),
                     ("terra", lambda r: r["s1_model"] == "gpt-5.6-terra")):
        G = [r for r in rows if sel(r)]
        v = {s: [r[f"{s}_contam"] == "True" for r in G] for s in ("s1", "s2", "s3")}
        strata = [r["benchmark"] for r in G]
        res = {"n": len(G), "flag_rate": {s: round(sum(v[s]) / len(G), 4) for s in v}, "pairs": {}}
        print(f"\n{grp}: n={len(G)} flag counts", {s: sum(v[s]) for s in v})
        for a, b in (("s1", "s2"), ("s1", "s3"), ("s2", "s3")):
            k = kappa(v[a], v[b])
            obs, nm, ci, p = perm(v[a], v[b], strata)
            pa, pb = sum(v[a]) / len(G), sum(v[b]) / len(G)
            lift = (obs / len(G)) / (pa * pb) if pa * pb else float("nan")
            res["pairs"][f"{a}-{b}"] = {"kappa": round(k, 3), "both": obs, "null_mean": round(nm, 2),
                                        "null_95": ci, "lift": round(lift, 2), "perm_p": round(p, 4)}
            print(f"  {a}-{b}: kappa={k:.3f} both={obs} null(within-benchmark)={nm:.1f} {ci} lift={lift:.1f} p={p:.4f}")
        lone = collections.Counter()
        for r in G:
            fl = [s for s in ("s1", "s2", "s3") if r[f"{s}_contam"] == "True"]
            if len(fl) == 1:
                lone[fl[0]] += 1
        tot = sum(lone.values())
        chi = sum((lone[s] - tot / 3) ** 2 / (tot / 3) for s in ("s1", "s2", "s3")) if tot else float("nan")
        pchi = math.exp(-chi / 2)  # chi-square survival with 2 df
        res["lone_flag_by_slot"] = dict(lone)
        res["lone_chi2"] = round(chi, 2)
        res["lone_p"] = round(pchi, 4)
        print(f"  lone flags by slot {dict(lone)} chi2(2df)={chi:.2f} p={pchi:.4f}")
        out[grp] = res
    json.dump(out, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
