"""Usage: python3 -I sess_grep.py <events.jsonl> <task> <agent> <regex> [fields=input,output,text] [ctx=150] [maxhits=60] [imin=0] [imax=1e9]
Prints step index, kind, name and a snippet around each regex match."""
import json, re, sys
ev, task, agent, rx = sys.argv[1:5]
fields = (sys.argv[5] if len(sys.argv) > 5 else "input,output").split(",")
ctx = int(sys.argv[6]) if len(sys.argv) > 6 else 150
mx = int(sys.argv[7]) if len(sys.argv) > 7 else 60
imin = int(sys.argv[8]) if len(sys.argv) > 8 else 0
imax = int(sys.argv[9]) if len(sys.argv) > 9 else 10**9
r = re.compile(rx, re.I)
n = 0
for line in open(ev):
    e = json.loads(line)
    if e.get("task") != task or e.get("agent") != agent: continue
    if not (imin <= e.get("i", 0) <= imax): continue
    for f in fields:
        t = e.get(f)
        if not isinstance(t, str): t = json.dumps(t) if t is not None else ""
        for m in r.finditer(t):
            a, b = max(0, m.start() - ctx), min(len(t), m.end() + ctx)
            print(f"[{e['i']}] {e.get('kind')} {e.get('name')} {f}: ...{t[a:b]!r}...")
            n += 1
            if n >= mx: sys.exit(0)
            break
