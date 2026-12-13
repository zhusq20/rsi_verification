"""Condensed session view. usage: brief.py session.json start end [maxin=200] [maxk=300] [outregex] [maxout=300]
Prints per step: k/x truncated, tool inputs truncated, and output lines matching outregex (if given)."""
import json, sys, re
s = json.load(open(sys.argv[1])); st = s["steps"]; n = len(st)
a = int(sys.argv[2]); b = int(sys.argv[3])
if a < 0: a += n
if b < 0: b += n
mi = int(sys.argv[4]) if len(sys.argv) > 4 else 200
mk = int(sys.argv[5]) if len(sys.argv) > 5 else 300
rx = re.compile(sys.argv[6], re.I) if len(sys.argv) > 6 and sys.argv[6] else None
mo = int(sys.argv[7]) if len(sys.argv) > 7 else 300
def c(t, m):
    t = t if isinstance(t, str) else json.dumps(t)
    t = t.replace("\n", " | ")
    return t if len(t) <= m else t[:m] + f"…[+{len(t)-m}]"
for i in range(max(0, a), min(n, b)):
    x = st[i]; r = x.get("r")
    if r == "gap": print(f"[{i}] gap n={x.get('n')}"); continue
    if r == "cmp": print(f"[{i}] cmp {c(x.get('x','') or x.get('k',''), mk)}"); continue
    line = f"[{i}] {r}"
    if x.get("k"): line += " k: " + c(x["k"], mk)
    if x.get("x"): line += " x: " + c(x["x"], mk)
    print(line)
    for cc in x.get("c", []) or []:
        inp = cc.get("i", "")
        if isinstance(inp, dict):
            inp = inp.get("command") or inp.get("description") or json.dumps(inp)
        else:
            try:
                d = json.loads(inp); inp = d.get("command") or d.get("file_path") or inp
            except Exception: pass
        print("   >", cc.get("n"), c(inp, mi))
        if rx is not None and cc.get("o"):
            o = cc["o"] if isinstance(cc["o"], str) else json.dumps(cc["o"])
            hits = [l for l in o.split("\n") if rx.search(l)]
            for h in hits[:12]: print("     <", h[:mo])
