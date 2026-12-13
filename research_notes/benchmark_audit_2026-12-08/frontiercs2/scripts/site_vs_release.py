"""Compare the website leaderboard (frontier-cs.org/assets/js/fcs2-data.js, read as text) with the HF release.
usage: python3 -I site_vs_release.py <fcs2-data.js> <formal-results.json>
Parses PASS={id:[pct,n_pass,n]} and RUNS=[[model, domain, task, score, pass],...] with regexes (no JS executed).
"""
import re, sys, json, collections

s = open(sys.argv[1]).read()
d = json.load(open(sys.argv[2]))
m = re.search(r"PASS=\{(.*?)\}", s)
site_pass = {}
for k, pct, npass, n in re.findall(r'"?([\w\-]+)"?:\[([\d.]+),(\d+),(\d+)\]', m.group(1)):
    site_pass[k] = (float(pct), int(npass), int(n))
alias = {"fable": "fable51", "carbon": "carbon-g"}
rel = collections.defaultdict(lambda: [0, 0])
for r in d["runs"]:
    rel[r["model_id"]][0] += r["verdict"] == "PASS"
    rel[r["model_id"]][1] += 1
print("model        site(pass/n)   release(pass/n)")
for k, v in sorted(site_pass.items()):
    rk = alias.get(k, k)
    rv = rel.get(rk)
    flag = "" if rv and rv[0] == v[1] and rv[1] == v[2] else "  <-- differs"
    print(f"{k:14s} {v[1]:2d}/{v[2]:2d} ({v[0]}%)   {rv[0] if rv else None}/{rv[1] if rv else None}{flag}")

# RUNS
i = s.find("RUNS=[")
j = s.find("]]", i)
body = s[i + 5:j + 2]
runs = json.loads(re.sub(r"([,\[])(-?)\.(\d)", r"\1\g<2>0.\3", body))
print("\nsite RUNS rows:", len(runs))
# map task display names to release task ids via TASKS_RAW last field? use release display_name
disp = {t["display_name"]: t["task"] for t in d["tasks"]}
site_name = {t.get("site_task_name"): t["task"] for t in d["tasks"] if t.get("site_task_name")}
R = {(r["model_id"], r["task"]): r for r in d["runs"]}
diff = []
unmapped = set()
for mdl, dom, tname, score, ok in runs:
    tid = site_name.get(tname) or disp.get(tname)
    if tid is None:
        unmapped.add(tname); continue
    r = R.get((alias.get(mdl, mdl), tid))
    if r is None:
        diff.append((mdl, tname, "no release record")); continue
    rv = 1 if r["verdict"] == "PASS" else 0
    rs = r["score"] or 0
    if rv != ok or abs(rs - score) > 0.01:
        diff.append((mdl, tname, f"site score {score} pass {ok} | release score {round(rs,2)} pass {rv} | {r['result_source'][:50]}"))
print("unmapped task names:", unmapped)
print("site rows that differ from release:", len(diff))
c = collections.Counter(x[0] for x in diff)
print(c)
for x in diff[:60]:
    print("  ", x)
