"""Regex search over events.jsonl.

Usage: python3 -I grep_events.py <events.jsonl> <regex> [fields=input,output] [kinds=tool,text,k] [max_examples=30] [ctx=160]
Prints per-agent session counts (sessions with >=1 hit) and example snippets.
"""
import collections
import json
import re
import sys

path, pat = sys.argv[1], sys.argv[2]
fields = (sys.argv[3] if len(sys.argv) > 3 else "input,output").split(",")
kinds = set((sys.argv[4] if len(sys.argv) > 4 else "tool,text,k,note").split(","))
maxex = int(sys.argv[5]) if len(sys.argv) > 5 else 30
ctx = int(sys.argv[6]) if len(sys.argv) > 6 else 160
rx = re.compile(pat, re.I)
sess = collections.defaultdict(set)
hits = collections.Counter()
ex = []
for line in open(path):
    e = json.loads(line)
    if e["kind"] not in kinds:
        continue
    for f in fields:
        v = e.get(f)
        if not v:
            continue
        m = rx.search(v)
        if m:
            key = (e["task"], e["agent"])
            sess[e["agent"]].add(e["task"])
            hits[key] += 1
            if len(ex) < maxex:
                s = max(0, m.start() - ctx)
                ex.append(f"[{e['task']}/{e['agent']} #{e['i']} {e['kind']}:{f}] " + v[s:m.end() + ctx].replace("\n", " ⏎ "))
            break
print("sessions with hits per agent:", {a: len(t) for a, t in sorted(sess.items())})
print("total sessions:", sum(len(t) for t in sess.values()))
for k, v in hits.most_common(15):
    print("  ", k, v)
print("---- examples")
for x in ex:
    print(x)
    print()
