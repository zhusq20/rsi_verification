"""Usage: python3 -I sgrep2.py <task> <agent> <regex> [ctx=150] [fields=input,output] [maxhits=200] [kinds=tool,text,k,note]
Prints step index, kind, name, field and snippet around each match (first match per field)."""
import json, re, sys
EV = "/tmp/claude-1015/s/257859021507/scratchpad/fml/events.jsonl"
task, agent, pat = sys.argv[1], sys.argv[2], sys.argv[3]
ctx = int(sys.argv[4]) if len(sys.argv) > 4 else 150
fields = (sys.argv[5] if len(sys.argv) > 5 else "input,output").split(",")
maxh = int(sys.argv[6]) if len(sys.argv) > 6 else 200
kinds = set((sys.argv[7] if len(sys.argv) > 7 else "tool,text,k,note").split(","))
rx = re.compile(pat, re.I)
n = 0
for line in open(EV):
    e = json.loads(line)
    if e["task"] != task or e["agent"] != agent or e["kind"] not in kinds:
        continue
    for f in fields:
        v = e.get(f) or ""
        m = rx.search(v)
        if m:
            s = max(0, m.start() - ctx)
            print(f"#{e['i']} {e['kind']}/{e.get('name')} [{f}] " + v[s:m.end() + ctx].replace("\n", " | "))
            n += 1
            break
    if n >= maxh:
        break
print("hits:", n)
