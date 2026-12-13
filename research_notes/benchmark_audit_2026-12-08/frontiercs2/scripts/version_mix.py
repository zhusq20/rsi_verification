"""Records judged on a different task version than the rest: checks_total (number of hidden workload x metric checks)
differs from the task's most common value. Read-only on formal-results.json.
usage: python3 -I version_mix.py <formal-results.json> <out.csv>"""
import json, sys, csv, collections
d = json.load(open(sys.argv[1]))
by = collections.defaultdict(list)
for r in d["runs"]:
    if r["checks_total"]:
        by[r["task"]].append(r)
rows = []
for t, v in sorted(by.items()):
    mode, nmode = collections.Counter(r["checks_total"] for r in v).most_common(1)[0]
    for r in v:
        if r["checks_total"] != mode:
            rows.append(dict(task=t, model=r["model_id"], created=r["created_at"][:10], checks_total=r["checks_total"],
                             task_mode_checks_total=mode, n_at_mode=nmode, verdict=r["verdict"], score=r["score"],
                             result_source=r["result_source"]))
with open(sys.argv[2], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r["task"], r["model"], r["created"], r["checks_total"], "vs", r["task_mode_checks_total"], r["verdict"], r["result_source"][:50])
print("records off the modal checks_total:", len(rows), "tasks:", len({r['task'] for r in rows}))
