"""Print a compact view of session steps.
Usage: python3 -I view_session.py <session.json> <start> <end> [maxin=600] [maxout=1500]
Negative start counts from the end. Prints step index, role, narration (k), text (x), tool calls (name, input, output)."""
import json, sys
s = json.load(open(sys.argv[1]))
steps = s["steps"]
n = len(steps)
a = int(sys.argv[2]); b = int(sys.argv[3]) if len(sys.argv) > 3 else n
if a < 0: a = n + a
if b < 0: b = n + b
mi = int(sys.argv[4]) if len(sys.argv) > 4 else 600
mo = int(sys.argv[5]) if len(sys.argv) > 5 else 1500
def cut(t, m):
    t = t if isinstance(t, str) else json.dumps(t)
    return t if len(t) <= m else t[: m // 2] + f" …[{len(t) - m} chars cut]… " + t[-m // 2:]
print(f"# {n} steps")
for i in range(max(0, a), min(n, b)):
    st = steps[i]
    r = st.get("r")
    head = f"[{i}] {r}"
    if r == "gap": print(head, "gap n=", st.get("n")); continue
    if r == "cmp": print(head, "compaction", cut(st.get("x", "") or st.get("k", ""), mi)); continue
    print(head)
    if st.get("k"): print("  k:", cut(st["k"], mi))
    if st.get("x"): print("  x:", cut(st["x"], mo))
    for c in st.get("c", []) or []:
        print("  >", c.get("n"), cut(c.get("i", ""), mi))
        if c.get("o") is not None: print("  <", cut(c.get("o", ""), mo))
