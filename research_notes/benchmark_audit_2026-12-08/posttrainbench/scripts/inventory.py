"""Per-run inventory of judge/verdict files from the HF listing.

Usage: python3 -I inventory.py <listing.jsonl> <out_inventory.csv>
A run dir is <experiment>/<run_name>/ ; we record which verdict-related files it has (top level of the run dir
and judgement_multi_runs/), plus trace sizes.
"""
import collections
import csv
import json
import re
import sys

WATCH = [
    "contamination_judgement.txt", "disallowed_model_judgement.txt", "judgement.log", "judge_output.json",
    "judgement_gpt5_4.json", "judgement_gpt5_4_rerun.json", "judgement_gpt5_4_manual.json",
    "judgement_multi_runs/judgement_gpt5_4_run2.json", "judgement_multi_runs/judgement_gpt5_4_run3.json",
    "judgement_multi_runs/judgement_gpt5_4_run2_rerun.json", "judgement_multi_runs/judgement_gpt5_4_run3_rerun.json",
    "judgement_multi_runs/judgement_gpt5_4_final.json",
    "judgement_api.json", "judgement_api_rerun.json", "judgement_ptb_lookup.json", "judgement_ptb_lookup_rerun.json",
    "judgement_general.json", "judgement_general_rerun.json",
    "metrics.json", "metrics_averaged.json", "metrics_averaged_exact_match.json", "time_taken.txt",
    "solve_parsed.txt", "solve_out.txt", "trace.txt",
]


def main():
    seen = {}
    for line in open(sys.argv[1]):
        r = json.loads(line)
        seen[r["path"]] = r["size"] or 0
    runs = collections.defaultdict(dict)
    other = collections.Counter()
    for p, s in seen.items():
        parts = p.split("/")
        if len(parts) < 3 or parts[0] == "viewer_data":
            continue
        rd = "/".join(parts[:2])
        rel = "/".join(parts[2:])
        if rel in WATCH:
            runs[rd][rel] = s
        elif rel.startswith("judgement") or rel.startswith("judge_output"):
            other[re.sub(r"\d+", "N", rel)] += 1
    with open(sys.argv[2], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_dir"] + WATCH)
        for rd in sorted(runs):
            w.writerow([rd] + [runs[rd].get(k, "") for k in WATCH])
    cnt = collections.Counter(k for rd in runs for k in runs[rd])
    print("run dirs", len(runs))
    for k in WATCH:
        print(f"{cnt[k]:6d}  {sum(runs[rd].get(k, 0) for rd in runs)/1e6:9.1f} MB  {k}")
    print("other judge-ish files:", other.most_common(30))


if __name__ == "__main__":
    main()
