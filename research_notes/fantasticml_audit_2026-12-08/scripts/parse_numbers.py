"""Parse 'Numbers' tables (raw per-setting values) from rendered task text files.
Usage: python3 -I parse_numbers.py <txtdir> <out.json>"""
import json, os, re, sys
AG = ["Claude Fable 5.2","Claude Opus 5.5","GPT-6.2 Astra","Gemini 4 Carbon","Muse Wonder Full","Qwen4-Max","Kimi K3.1 Pro"]
d = sys.argv[1]
out = {}
for fn in sorted(os.listdir(d)):
    if not fn.endswith(".task.txt"): continue
    slug = fn[:-9]
    lines = open(os.path.join(d, fn)).read().split("\n")
    # settings
    try:
        i0 = lines.index("Scored settings")
    except ValueError:
        i0 = None
    settings = []
    if i0 is not None:
        for l in lines[i0+1:]:
            if l.startswith("Order"): break
            settings.append(l.strip())
    # order with scores
    order = []
    try:
        j = lines.index("Order")
        for l in lines[j+2:]:
            if l.startswith("Measurements"): break
            order.append(l.strip())
    except ValueError: pass
    tables = []
    cur = None
    for idx, l in enumerate(lines):
        if l.strip().startswith("| Method |") or l.strip().startswith("| Method"):
            # header
            cur = {"header": [c.strip() for c in l.split("|")[1:]], "rows": {}, "ctx": lines[max(0, idx-3):idx]}
            tables.append(cur)
            continue
        if cur is not None:
            if l.startswith(" | "):
                cells = [c.strip() for c in l.split("|")[1:]]
                cur["rows"][cells[0]] = cells[1:]
            else:
                cur = None
    out[slug] = {"settings": settings, "order": order, "tables": tables}
json.dump(out, open(sys.argv[2], "w"), indent=1)
# summary
for slug, v in out.items():
    print(slug, "settings:", len(v["settings"]), "tables:", len(v["tables"]))
    for t in v["tables"]:
        missing = [a for a in AG if a not in t["rows"]]
        if missing: print("   MISSING agents in table", t["header"][:6], missing)
        for a in AG:
            if a in t["rows"]:
                bad = [x for x in t["rows"][a] if not re.match(r"^-?[0-9.]+(e-?\d+)?%?$", x)]
                if bad: print("   non-numeric", a, t["rows"][a])
