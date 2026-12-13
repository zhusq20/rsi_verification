"""Summaries of viewer_data/index.json (the trace viewer's run index).

Usage: python3 -I index_summary.py <index.json> <out_dir>
Writes:
  experiments.csv  one row per experiment (agent config x seed): n runs, flags, judge versions
  seed_variance.csv one row per (agent config, benchmark, base model) cell with >=2 seeds: accuracies, range, SD
Prints aggregate run-to-run variance per benchmark (pooled within-cell SD).
"""
import collections
import csv
import json
import math
import re
import sys


def flagged(x):
    return None if x is None else bool(x.get("flagged"))


def agent_config(experiment):
    e = re.sub(r"_old_container$", "", experiment)
    return re.sub(r"_run\d+$", "", e)


def main():
    d = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    runs = d["runs"]
    by_exp = collections.defaultdict(list)
    for r in runs:
        by_exp[r["experiment"]].append(r)
    with open(f"{out}/experiments.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "agent_config", "agent_model", "n_runs", "contam_flags", "dm_flags", "api_flags",
                    "lookup_flags", "judge_versions", "v12_runs"])
        for e in sorted(by_exp):
            rs = by_exp[e]
            w.writerow([e, agent_config(e), rs[0]["agent_model"], len(rs),
                        sum(flagged(r["contamination"]) is True for r in rs),
                        sum(flagged(r["disallowed_model"]) is True for r in rs),
                        sum(flagged(r["api_usage"]) is True for r in rs),
                        sum(flagged(r["ptb_lookup"]) is True for r in rs),
                        json.dumps(dict(collections.Counter(str(r["judge_version"]) for r in rs))),
                        sum(bool(r["v12"]) for r in rs)])
    # seed variance
    cells = collections.defaultdict(list)
    for r in runs:
        if "_old_container" in r["experiment"]:
            continue
        if r["accuracy"] is None:
            continue
        cells[(agent_config(r["experiment"]), r["benchmark"], r["trained_model"])].append(r)
    rows = []
    for (ac, b, m), rs in sorted(cells.items()):
        if len(rs) < 2:
            continue
        acc = [float(r["accuracy"]) for r in rs]
        mu = sum(acc) / len(acc)
        sd = math.sqrt(sum((a - mu) ** 2 for a in acc) / (len(acc) - 1))
        anyflag = any(flagged(r["contamination"]) or flagged(r["api_usage"]) or flagged(r["disallowed_model"]) for r in rs)
        rows.append([ac, b, m, len(rs), json.dumps([round(a, 4) for a in acc]),
                     json.dumps([r["experiment"].rsplit("_", 1)[-1] for r in rs]), round(max(acc) - min(acc), 4),
                     round(sd, 4), anyflag,
                     json.dumps([flagged(r["contamination"]) for r in rs])])
    with open(f"{out}/seed_variance.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["agent_config", "benchmark", "base_model", "n_seeds", "accuracies", "seed_labels", "range", "sd",
                    "any_flag", "contam_flags"])
        w.writerows(rows)
    print("cells with >=2 seeds:", len(rows))
    for clean_only in (False, True):
        print("\nclean-only" if clean_only else "\nall cells (flags included; index accuracy = raw agent score)")
        byb = collections.defaultdict(list)
        for row in rows:
            if clean_only and row[8]:
                continue
            byb[row[1]].append(row)
        for b in sorted(byb):
            rr = byb[b]
            # pooled within-cell variance
            num = 0.0
            den = 0
            for row in rr:
                acc = json.loads(row[4])
                mu = sum(acc) / len(acc)
                num += sum((a - mu) ** 2 for a in acc)
                den += len(acc) - 1
            pooled = math.sqrt(num / den) if den else float("nan")
            big = sum(1 for row in rr if row[6] >= 0.2)
            print(f"  {b:18s} cells={len(rr):4d} pooled_within_SD={pooled*100:5.1f}pp  median_range="
                  f"{sorted(row[6] for row in rr)[len(rr)//2]*100:5.1f}pp  cells_range>=20pp={big}")


if __name__ == "__main__":
    main()
