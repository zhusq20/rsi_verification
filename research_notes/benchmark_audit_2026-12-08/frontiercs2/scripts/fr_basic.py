"""Basic consistency checks on FrontierCS 2 metadata/formal-results.json (read-only, no downloaded code run).
usage: python3 -I fr_basic.py <formal-results.json>
Prints:
  1. verdict vs per-metric checks (is PASS == all checks passed?)
  2. score>reference but FAIL, PASS but score<=reference
  3. paper (v1, 2026-10-21) numbers vs the current release for the 12 paper agents
"""
import json, sys, collections

d = json.load(open(sys.argv[1]))
R = d["runs"]

print("== 1. verdict vs checks ==")
c = collections.Counter()
odd = []
for r in R:
    allpass = r["checks_total"] and r["checks_passed"] == r["checks_total"]
    key = (r["verdict"], bool(allpass), r["metrics_all_beaten"])
    c[key] += 1
    if (r["verdict"] == "PASS") != bool(allpass):
        odd.append(r)
for k, v in sorted(c.items(), key=str):
    print(k, v)
print("verdict disagrees with all-checks-passed:", len(odd))
for r in odd[:40]:
    print("  ", r["record_id"], r["verdict"], r["checks_passed"], "/", r["checks_total"], r["metrics_all_beaten"],
          "score", None if r["score"] is None else round(r["score"], 2), "ref",
          None if r["reference_score"] is None else round(r["reference_score"], 2), r["result_source"][:60])

print("\n== 2. score vs reference ==")
above_fail = [r for r in R if r["verdict"] == "FAIL" and r["score"] is not None and r["reference_score"] is not None and r["score"] > r["reference_score"]]
above = [r for r in R if r["score"] is not None and r["reference_score"] is not None and r["score"] > r["reference_score"]]
pass_below = [r for r in R if r["verdict"] == "PASS" and r["score"] is not None and r["reference_score"] is not None and r["score"] <= r["reference_score"]]
print("runs with score > reference:", len(above), " of which FAIL:", len(above_fail))
print("PASS with score <= reference:", len(pass_below))
for r in pass_below[:15]:
    print("  ", r["record_id"], round(r["score"], 3), round(r["reference_score"], 3))

print("\n== 3. paper numbers vs current release ==")
paper = {  # Figure 2 pass rate (%) and Figure 6 mean margin
    "opus": (58, 9.4), "astra": (44, 7.1), "gemini": (40, 2.1), "sol": (35, 5.7), "glm": (25, 1.8),
    "k3": (21, -1.2), "wonder": (21, 4.1), "ds": (15, 0.5), "muse": (12, -3.3), "qwen": (12, -6.4),
    "glmf": (12, -8.4), "step": (8, -10.6)}
by = collections.defaultdict(list)
for r in R:
    by[r["model_id"]].append(r)
for m, (pp, pm) in paper.items():
    v = by[m]
    p = sum(r["verdict"] == "PASS" for r in v)
    margins = [(r["score"] or 0) - r["reference_score"] for r in v if r["reference_score"] is not None]
    mm = sum(margins) / len(margins) if margins else float("nan")
    print(f"{m:8s} paper {pp:3d}% ({pp*48/100:.1f}/48)  now {100*p/len(v):5.1f}% ({p}/{len(v)})  "
          f"paper margin {pm:+.1f}  now {mm:+.1f} (n={len(margins)})")
pm12 = set(paper)
tasks = collections.defaultdict(list)
for r in R:
    if r["model_id"] in pm12:
        tasks[r["task"]].append(r["verdict"] == "PASS")
nopass = sorted(t for t, v in tasks.items() if not any(v))
print("tasks no paper-agent run passes now:", len(nopass), nopass)

# runs created after the paper (2026-10-21) among the 12 paper agents
late = [r for r in R if r["model_id"] in pm12 and r["created_at"] > "2026-10-21"]
print("accepted runs of paper agents created after 2026-10-21:", len(late))
for r in late:
    print("  ", r["record_id"], r["created_at"][:10], r["verdict"], r["result_source"][:70])
src = collections.Counter(r["result_source"][:70] for r in R if r["model_id"] in pm12)
print(src)
