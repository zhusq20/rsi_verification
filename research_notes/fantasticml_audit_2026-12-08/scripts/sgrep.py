"""Grep one session's events. usage: sgrep.py events.jsonl task agent regex [fields=input,output] [ctx=200] [maxhits=200]"""
import json, re, sys
path, task, agent, pat = sys.argv[1:5]
fields = (sys.argv[5] if len(sys.argv) > 5 else "input,output").split(",")
ctx = int(sys.argv[6]) if len(sys.argv) > 6 else 200
mh = int(sys.argv[7]) if len(sys.argv) > 7 else 200
rx = re.compile(pat, re.I)
n = 0
for line in open(path):
    e = json.loads(line)
    if e['task'] != task or e['agent'] != agent: continue
    for f in fields:
        v = e.get(f) or ''
        m = rx.search(v)
        if m:
            s = max(0, m.start() - ctx)
            print(f"[{e['i']} {e['role']} {e['kind']} {e.get('name')} {f}] " + v[s:m.end() + ctx].replace("\n", " | "))
            n += 1
            break
    if n >= mh: break
