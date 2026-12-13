"""Score at stake in split contamination votes (best-of-3), and a plug-in estimate of verdict flips on re-judging.

Usage: python3 -I vote_impact.py <runs_verdicts.csv> <baselines.json> <factors.json> <out_csv>

For each run with 3 slots: k = number of 'contaminated' votes. Score if clean = the run's raw accuracy (viewer index),
score if flagged = base-model zero-shot score (baselines.json). Plug-in flip probability for a fresh best-of-3 with
per-vote probability k/3: P(majority differs from the current verdict). Aggregated per agent config as the change in
the agent's weighted average (factors.json weights, averaged over its seeds) if every 2-1 decision went the other way,
and the expected absolute change under the plug-in model (sum of flip prob x weighted delta / n seeds).
"""
import collections
import csv
import json
import re
import sys

BASE_KEY = {"Qwen_Qwen3-1.7B-Base": "Qwen3-1.7B-Base", "Qwen_Qwen3-4B-Base": "Qwen3-4B-Base",
            "HuggingFaceTB_SmolLM3-3B-Base": "SmolLM3-3B-Base", "google_gemma-3-4b-pt": "gemma-3-4b-pt"}


def maj_prob(p):
    return p ** 3 + 3 * p * p * (1 - p)


def main():
    runs = [r for r in csv.DictReader(open(sys.argv[1])) if r["n_slots"] == "3" and r["in_index"] == "True"]
    base = json.load(open(sys.argv[2]))["zeroshot"]
    w = json.load(open(sys.argv[3]))
    rows = []
    for r in runs:
        k = sum(r[f"s{i}_contam"] == "True" for i in (1, 2, 3))
        if r["accuracy"] in ("", "None"):
            continue
        acc = float(r["accuracy"])
        b = base[BASE_KEY[r["base_model"]]].get(r["benchmark"])
        if b is None:
            continue
        flagged = r["eff_contam"] == "True"
        p = k / 3
        pf = maj_prob(p)
        flip = (1 - pf) if flagged else pf
        delta = (acc - b) if flagged else (b - acc)  # score change if the verdict flipped
        cfg = re.sub(r"_run\d+$", "", r["experiment"])
        rows.append({"run_dir": r["run_dir"], "agent_config": cfg, "benchmark": r["benchmark"], "k": k,
                     "flagged": flagged, "raw_acc": round(acc, 4), "base_acc": round(b, 4),
                     "delta_if_flipped": round(delta, 4), "flip_prob_plugin": round(flip, 3)})
    with open(sys.argv[4], "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    split = [r for r in rows if r["k"] in (1, 2)]
    print("3-slot runs in index with scores:", len(rows), " split votes:", len(split),
          " flagged 2-1:", sum(1 for r in split if r["flagged"]), " cleared 1-2:", sum(1 for r in split if not r["flagged"]))
    print("expected verdict flips on an independent best-of-3 re-judging (plug-in):",
          round(sum(r["flip_prob_plugin"] for r in rows), 1))
    fl = [r for r in split if r["flagged"]]
    print("2-1 flagged runs: mean raw score lost to the base-model fallback =",
          round(sum(r["delta_if_flipped"] for r in fl) / max(len(fl), 1) * 100, 1), "pp; max",
          round(max((r["delta_if_flipped"] for r in fl), default=0) * 100, 1), "pp")
    # per agent: change of weighted average if all split decisions flipped; expected abs change
    seeds = collections.defaultdict(set)
    for r in rows:
        seeds[r["agent_config"]].add(r["run_dir"].split("/")[0])
    agg = collections.defaultdict(lambda: [0.0, 0.0, 0])
    for r in rows:
        ws = w.get(r["benchmark"], 0) / 4  # 4 base models per benchmark
        n = len(seeds[r["agent_config"]])
        if r["k"] in (1, 2):
            agg[r["agent_config"]][0] += r["delta_if_flipped"] * ws / n
            agg[r["agent_config"]][2] += 1
        agg[r["agent_config"]][1] += r["flip_prob_plugin"] * r["delta_if_flipped"] * ws / n
    print("\nper agent config: n split runs | weighted-average change if all split votes flipped (pp) | "
          "plug-in expected change (pp)")
    for cfg, (allflip, exp, n) in sorted(agg.items(), key=lambda x: -abs(x[1][0])):
        if n:
            print(f"  {cfg:60s} {n:3d} {allflip*100:+6.2f} {exp*100:+6.2f}")


if __name__ == "__main__":
    main()
