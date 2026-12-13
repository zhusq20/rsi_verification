"""(B-cases agent) Usage: python3 -I bcases_sg.py <task> <agent> <regex> [ctx=150] [max=60] [fields=input,output] [lo=0] [hi=1e9]"""
import json, re, sys
EV = "/tmp/claude-1015/s/257859021507/scratchpad/fml/events.jsonl"
task, agent, pat = sys.argv[1], sys.argv[2], sys.argv[3]
ctx = int(sys.argv[4]) if len(sys.argv) > 4 else 150
mx = int(sys.argv[5]) if len(sys.argv) > 5 else 60
fields = (sys.argv[6] if len(sys.argv) > 6 else "input,output").split(",")
lo = int(sys.argv[7]) if len(sys.argv) > 7 else 0
hi = int(sys.argv[8]) if len(sys.argv) > 8 else 10**9
rx = re.compile(pat, re.I)
n = 0
for line in open(EV):
    e = json.loads(line)
    if e["task"] != task or e["agent"] != agent: continue
    if not (lo <= e["i"] <= hi): continue
    for f in fields:
        v = e.get(f)
        if not v or not isinstance(v, str): continue
        ms = list(rx.finditer(v))
        if not ms: continue
        m = ms[0]
        s = v[max(0, m.start()-ctx): m.end()+ctx].replace("\n", " | ")
        print(f"[{e['i']}] {e['kind']}:{e.get('name')} {f} ({len(ms)} hits): {s}")
        n += 1
        break
    if n >= mx: break
