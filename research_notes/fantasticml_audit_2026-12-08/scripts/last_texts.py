"""Print the last K assistant texts / narrations (and optionally tool outputs) of one session that match a regex.
Usage: python3 -I last_texts.py <events.jsonl> <task> <agent> <regex> [K=5] [kinds=text] [maxc=1500]"""
import json, re, sys
ev, task, agent, pat = sys.argv[1:5]
K = int(sys.argv[5]) if len(sys.argv) > 5 else 5
kinds = set((sys.argv[6] if len(sys.argv) > 6 else "text").split(","))
maxc = int(sys.argv[7]) if len(sys.argv) > 7 else 1500
rx = re.compile(pat, re.I)
hits = []
for line in open(ev):
    if f'"task": "{task}", "agent": "{agent}"' not in line[:200]: continue
    e = json.loads(line)
    if e["kind"] not in kinds: continue
    v = (e.get("output") or "") + ("\n[IN] " + e["input"] if e.get("input") and e["kind"] == "tool" else "")
    if rx.search(v): hits.append((e["i"], e["kind"], e.get("name"), v))
for i, k, n, v in hits[-K:]:
    print(f"--- step {i} {k} {n or ''}")
    print(v[:maxc])
