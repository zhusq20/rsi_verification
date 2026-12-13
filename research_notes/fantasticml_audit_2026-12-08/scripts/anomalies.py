"""Flag agent per-setting values that are missing or worse than the starter.
Usage: python3 -I anomalies.py <txtdir> <numbers.json>"""
import json, os, re, sys
AG = ["Claude Fable 5.2","Claude Opus 5.5","GPT-6.2 Astra","Gemini 4 Carbon","Muse Wonder Full","Qwen4-Max","Kimi K3.1 Pro"]
d = sys.argv[1]
nums = json.load(open(sys.argv[2]))
def num(x):
    x = x.replace(",", "").replace("%", "")
    try: return float(x)
    except: return None
for slug, v in nums.items():
    lines = open(os.path.join(d, slug + ".task.txt")).read().split("\n")
    # find starter name from order list
    starter = None
    for o in v["order"]:
        if "starter" in o:
            starter = re.sub(r"starter.*$", "", o).strip()
    # find table positions & metric direction
    tix = [i for i, l in enumerate(lines) if l.strip().startswith("| Method")]
    for t, ti in zip(v["tables"], tix):
        dirn = None; title = None
        for k in range(ti, max(0, ti-400), -1):
            if "↑" in lines[k] or "↓" in lines[k]:
                dirn = "up" if "↑" in lines[k] else "down"; title = lines[k].strip()[:90]; break
        hdr = t["header"][1:]
        rows = t["rows"]
        srow = None
        if starter:
            for name in rows:
                if name.startswith(starter[:20]) or starter.startswith(name[:20]):
                    srow = rows[name]; break
        refs = {n: r for n, r in rows.items() if n not in AG}
        for a in AG:
            if a not in rows:
                print(f"{slug} | {title} | {a} | MISSING ROW (hdr {hdr})")
                continue
            for j, x in enumerate(rows[a]):
                xv = num(x)
                if xv is None:
                    print(f"{slug} | {title} | {a} | setting {hdr[j] if j < len(hdr) else j} | NON-NUMERIC '{x}'")
                    continue
                refvals = [num(r[j]) for r in refs.values() if j < len(r) and num(r[j]) is not None]
                if not refvals or dirn is None: continue
                worst = min(refvals) if dirn == "up" else max(refvals)
                sv = num(srow[j]) if srow and j < len(srow) else None
                bad = (xv < worst) if dirn == "up" else (xv > worst)
                if bad:
                    print(f"{slug} | {title} | {a} | setting {hdr[j]} | value {x} worse than every reference (worst ref {worst}, starter {sv}, best ref {max(refvals) if dirn=='up' else min(refvals)})")
