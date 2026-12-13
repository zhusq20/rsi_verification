"""Print new-file lines [a,b] of the submission diff ('+' and context lines). usage: diffctx.py code.json a b [file_substr]"""
import json, re, sys
d = json.load(open(sys.argv[1])); a, b = int(sys.argv[2]), int(sys.argv[3])
fs = sys.argv[4] if len(sys.argv) > 4 else ''
for f in d['files']:
    if fs not in f['file']: continue
    ln = 0
    for raw in f['diff'].split('\n'):
        m = re.match(r'@@ -\d+(?:,\d+)? \+(\d+)', raw)
        if m: ln = int(m.group(1)) - 1; continue
        if raw.startswith('+++') or raw.startswith('---') or raw.startswith('-'): continue
        ln += 1
        if a <= ln <= b: print(f'{ln:5d} {raw[:240]}')
