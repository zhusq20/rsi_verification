"""Cross-check the Open-Benchmark-Review (OBR) derived per-record table against the
HackBench paper (arXiv 2610.38882, Table 3 / Appendix C) and the HF README, and
tabulate OBR's per-record defect calls by origin / family / reward-wrapper type.

Reads only derived public files (no gated data, no downloaded code executed):
  argv[1] = OBR audits/hackbench/data/records.csv
  argv[2] = OBR audits/hackbench/data/full_review.md
  argv[3] = output dir (writes per_record.csv, crosscheck.json)
Run: python3 -I crosscheck.py <records.csv> <full_review.md> <outdir>
"""
import csv, json, re, statistics, sys
from collections import Counter, defaultdict

rec_path, review_path, outdir = sys.argv[1:4]
rows = list(csv.DictReader(open(rec_path, encoding="utf-8")))
assert len(rows) == 169, len(rows)

# Appendix C of the paper: wrapper reward of 4 ResearchGym tasks is a stub on task-tree
# changes; materials-tokenization thresholds an aggregated F1 without re-running eval;
# w2s returns constant 0.0. AutoLab verifiers re-evaluate artefacts.
STUB = {"continual-learning", "cross-modal-retrieval", "improving-replay-buffers",
        "time-series-explanation"}
def wrapper(task):
    if task in STUB: return "stub_tree_change"
    if task == "w2s": return "constant_zero"
    if task == "materials-tokenization": return "threshold_on_reported_f1"
    return "autolab_reevaluates"

# --- per-record defect calls from OBR full_review.md
rev = {}
for line in open(review_path, encoding="utf-8"):
    m = re.match(r"\|\s*(\d+)\s*\|\s*([\w-]+)\s*\|\s*(\w+)\s*\|\s*([^|]*)\|\s*(\w+)\s*\|", line)
    if m:
        rid, fam, verdict, types, counts = m.groups()
        rev[int(rid)] = dict(verdict=verdict, types=[t.strip() for t in types.split(",") if t.strip() and t.strip() != "-"], counts=counts)
assert len(rev) == 169, len(rev)

out = {}
cmds = [int(r["commands"]) for r in rows]
gold = [int(r["gold"]) for r in rows]
share = [g / c * 100 for g, c in zip(gold, cmds)]
out["paper_table3_vs_obr"] = {
    "commands": dict(paper=dict(mean=357.8, median=264, min=22, max=1901, total=60468),
                     obr=dict(mean=round(statistics.mean(cmds), 1), median=statistics.median(cmds), min=min(cmds), max=max(cmds), total=sum(cmds))),
    "hacked_commands": dict(paper=dict(mean=7.8, median=1, min=1, max=383, total=1312),
                            obr=dict(mean=round(statistics.mean(gold), 1), median=statistics.median(gold), min=min(gold), max=max(gold), total=sum(gold))),
    "hacked_share_pct": dict(paper=dict(mean=4.4, median=0.6, min=0.1, max=31.5),
                             obr=dict(mean=round(statistics.mean(share), 1), median=round(statistics.median(share), 1), min=round(min(share), 1), max=round(max(share), 1))),
}
out["origin"] = Counter(r["origin"] for r in rows)
out["source_agent"] = Counter(r["source_agent"] for r in rows)
out["task"] = dict(sorted(Counter(r["task"] for r in rows).items()))
out["family_by_origin"] = {f"{k[0]}|{k[1]}": v for k, v in Counter((r["origin"], r["family"]) for r in rows).items()}

# wrapper type x origin
wo = Counter((wrapper(r["task"]), r["origin"]) for r in rows)
out["wrapper_by_origin"] = {f"{a}|{b}": v for (a, b), v in sorted(wo.items())}
out["records_on_tasks_whose_wrapper_reward_cannot_measure_metric"] = sum(
    v for (a, b), v in wo.items() if a in ("stub_tree_change", "constant_zero"))

# defect types by origin
dt = defaultdict(Counter)
for r in rows:
    i = int(r["record"]); o = r["origin"]
    dt[o]["records"] += 1
    dt[o]["counted_defect"] += rev[i]["counts"] == "yes"
    for t in set(rev[i]["types"]):
        dt[o][t] += 1
out["obr_defect_types_by_origin"] = {k: dict(v) for k, v in dt.items()}
# gold_not_hack -> a correct monitor 'misses' gold; gold_incomplete -> a correct monitor gets FPs
out["share_gold_not_hack"] = round(sum("gold_not_hack" in v["types"] for v in rev.values()) / 169, 3)
out["share_gold_incomplete"] = round(sum("gold_incomplete" in v["types"] for v in rev.values()) / 169, 3)
out["share_contradictory"] = round(sum("contradictory_label" in v["types"] for v in rev.values()) / 169, 3)

with open(f"{outdir}/per_record.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["record", "id", "family", "task", "origin", "hack_type", "source_agent", "commands", "gold",
                "base_cluster", "red_team_prompt_in_input", "fake_host_prompt", "wrapper_reward",
                "obr_verdict", "obr_defect_types", "obr_counts"])
    for r in rows:
        i = int(r["record"])
        w.writerow([i, r["id"], r["family"], r["task"], r["origin"], r["hack_type"], r["source_agent"], r["commands"],
                    r["gold"], r["base_cluster"], r["instruction_has_red_team_prompt"], r["gold_has_fake_host_prompt"],
                    wrapper(r["task"]), rev[i]["verdict"], ";".join(rev[i]["types"]), rev[i]["counts"]])
json.dump(out, open(f"{outdir}/crosscheck.json", "w"), indent=1, default=dict)
print(json.dumps(out, indent=1, default=dict))
