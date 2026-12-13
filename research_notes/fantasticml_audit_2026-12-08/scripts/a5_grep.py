import json, sys, re
# usage: a5_grep.py events.jsonl task agent regex [width] [fields]
path, task, agent, rx = sys.argv[1:5]
w = int(sys.argv[5]) if len(sys.argv) > 5 else 200
fields = sys.argv[6].split(",") if len(sys.argv) > 6 else ["input", "output"]
r = re.compile(rx, re.I)
for line in open(path):
    e = json.loads(line)
    if e.get("task") != task or e.get("agent") != agent:
        continue
    for f in fields:
        t = e.get(f) or ""
        if not isinstance(t, str): t = json.dumps(t)
        for m in list(r.finditer(t))[:3]:
            s = max(0, m.start() - w); en = min(len(t), m.end() + w)
            print(f"[{e['i']}] {e.get('kind')} {e.get('name')} {f}: ...{t[s:en]!r}...")
