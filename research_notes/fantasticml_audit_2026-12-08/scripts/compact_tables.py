"""Compact view: per table, agent rows + starter + best/worst reference per column.
Usage: python3 -I compact_tables.py numbers.json txtdir slug [slug...]"""
import json, os, re, sys
AG = ["Claude Fable 5.2","Claude Opus 5.5","GPT-6.2 Astra","Gemini 4 Carbon","Muse Wonder Full","Qwen4-Max","Kimi K3.1 Pro"]
nums = json.load(open(sys.argv[1]))
def f(x):
    try: return float(x.replace(",", "").replace("†", ""))
    except: return None
for slug in sys.argv[3:]:
    v = nums[slug]
    lines = open(os.path.join(sys.argv[2], slug + ".task.txt")).read().split("\n")
    tix = [i for i, l in enumerate(lines) if l.strip().startswith("| Method")]
    print("=====", slug); print("  settings:", [s[:70] for s in v["settings"]])
    print("  order:", v["order"])
    for t, ti in zip(v["tables"], tix):
        title = next((lines[k].strip()[:70] for k in range(ti, max(0, ti-400), -1) if "↑" in lines[k] or "↓" in lines[k]), "?")
        print("  --", title, t["header"][1:])
        refs = {n: r for n, r in t["rows"].items() if n not in AG}
        for n, r in t["rows"].items():
            if n in AG: print(f"     {n:18s}", r)
        for n, r in refs.items():
            if "starter" in " ".join(v["order"]) and any(n in o and "starter" in o for o in v["order"]):
                print(f"     [starter] {n[:25]:25s}", r)
        cols = len(t["header"]) - 1
        lo = []; hi = []
        for j in range(cols):
            vals = [f(r[j]) for r in refs.values() if j < len(r) and f(r[j]) is not None]
            lo.append(min(vals) if vals else None); hi.append(max(vals) if vals else None)
        print("     [ref min]", lo); print("     [ref max]", hi)
