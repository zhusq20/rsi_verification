"""Evaluation-seed noise for the same final model (metrics_averaged.json: n eval runs of one checkpoint).

Usage: python3 -I eval_seed_sd.py <verdicts_git.jsonl>
Prints per benchmark: number of models with >=2 eval seeds, median and mean of the per-model SD of accuracy (pp).
"""
import collections
import json
import statistics
import sys

sd = collections.defaultdict(list)
for line in open(sys.argv[1]):
    r = json.loads(line)
    if not r["path"].endswith("/metrics_averaged.json") or not r["text"]:
        continue
    try:
        j = json.loads(r["text"])
    except Exception:  # noqa: BLE001
        continue
    bench = r["path"].split("/")[1].split("_")[0]
    accs = []
    if "per_seed" in j:  # {"per_seed": {seed: {"metrics": {"accuracy": ...}}}}
        accs = [v.get("metrics", {}).get("accuracy") for v in j["per_seed"].values()]
    elif "per_run" in j:
        accs = [v.get("accuracy") for v in j["per_run"]]
    accs = [a for a in accs if isinstance(a, (int, float))]
    if len(accs) >= 2:
        sd[bench].append(statistics.stdev(accs) * 100)
for b in sorted(sd):
    v = sd[b]
    print(f"{b:18s} models={len(v):4d} median_eval_seed_SD={statistics.median(v):5.2f}pp mean={statistics.mean(v):5.2f}pp")
