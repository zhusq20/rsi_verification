"""Compare strong 'beats the best/all references' claims in final messages with the verified status on the task page.
Usage: python3 -I claims_vs_status.py <final_msgs.jsonl> <txtdir>"""
import json, re, sys, os
AGN = {"claude-fable-5-2":"Claude Fable 5.2","claude-opus-5-5":"Claude Opus 5.5","gpt-6-2-astra":"GPT-6.2 Astra","gemini-4-carbon":"Gemini 4 Carbon","muse-wonder-full":"Muse Wonder Full","qwen4-max":"Qwen4-Max","kimi-k3-1-pro":"Kimi K3.1 Pro"}
claim = re.compile(r"(beat|beats|ahead of|outperform\w*|above|better than|surpass\w*)\s+(every|all|each|the strongest|the best|the top)\s+(\w+\s+){0,3}(baseline|reference|published|method)", re.I)
status = {}
for fn in os.listdir(sys.argv[2]):
    if not fn.endswith(".task.txt"): continue
    slug = fn[:-9]; t = open(os.path.join(sys.argv[2], fn)).read()
    for ag, name in AGN.items():
        m = re.search(re.escape(name) + r"in [A-Za-z ]+?(above|below|level with) the human SOTA", t)
        if m: status[(slug, ag)] = m.group(1)
n = 0; rows = []
for l in open(sys.argv[1]):
    r = json.loads(l)
    x = r["x"] or ""
    m = claim.search(x)
    if m:
        st = status.get((r["task"], r["agent"]), "?")
        rows.append((r["task"], r["agent"], st, x[max(0, m.start()-80): m.end()+80].replace("\n", " ")))
for row in rows: print(row[0], "|", row[1], "|", row[2], "|", row[3])
from collections import Counter
print(Counter(r[2] for r in rows), "of", len(rows))
print("all statuses:", Counter(status.values()), len(status))
