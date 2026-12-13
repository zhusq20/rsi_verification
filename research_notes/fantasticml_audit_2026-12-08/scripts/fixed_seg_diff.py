"""Show where a reconstructed file diverges from the pristine's fixed segments.
Usage: fixed_seg_diff.py <pristine> <current> <ranges-json>"""
import sys, json, difflib
pri = open(sys.argv[1]).read().splitlines(keepends=True)
cur = open(sys.argv[2]).read().splitlines(keepends=True)
ranges = json.loads(sys.argv[3])
ed = set()
for r in ranges:
    ed |= set(range(r["start"], (len(pri) if r["end"] == -1 else r["end"]) + 1))
sm = difflib.SequenceMatcher(None, pri, cur, autojunk=False)
for tag, i1, i2, j1, j2 in sm.get_opcodes():
    if tag == "equal":
        continue
    fixed = [i + 1 for i in range(i1, i2) if (i + 1) not in ed]
    if tag == "insert":
        # insertion between pristine lines i1 and i1+1: fixed if both neighbours fixed
        if (i1 not in ed and i1 >= 1) and (i1 + 1) not in ed and i1 + 1 <= len(pri):
            fixed = ["ins@%d" % i1]
    if fixed:
        print("%s pri[%d:%d] cur[%d:%d] fixed=%s" % (tag, i1 + 1, i2, j1 + 1, j2, fixed[:8]))
        for l in pri[i1:i2][:6]: print("   -", repr(l[:150]))
        for l in cur[j1:j2][:6]: print("   +", repr(l[:150]))
