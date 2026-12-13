"""Regex grep over text files with context. Usage: python3 -I grep_text.py <regex> <ctx> files..."""
import re, sys
rx = re.compile(sys.argv[1], re.I); ctx = int(sys.argv[2])
for fn in sys.argv[3:]:
    t = open(fn).read()
    for m in rx.finditer(t):
        s = max(0, m.start() - ctx); e = min(len(t), m.end() + ctx)
        print(f"{fn.split('/')[-1]}: ...{t[s:e]}...".replace("\n", " ⏎ "))
