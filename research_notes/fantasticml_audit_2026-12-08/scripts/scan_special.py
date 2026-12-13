"""Scan submitted diffs ('+' lines) for string-literal comparisons / keyed tables / size branches.
usage: scan_special.py <site/all> <slug2task.json> <repo/tasks> <out.tsv>"""
import json, re, sys, os, glob, html, collections
root, s2t_path, tasks_root, outp = sys.argv[1:5]
s2t = json.load(open(s2t_path))
STOP = set('cuda cpu mean sum none max min float float16 float32 float64 bfloat16 half train eval test val valid weight bias ' \
           'linear relu gelu silu tanh sigmoid adam adamw sgd auto true false default all any left right inf nan '.split())
def norm(s): return re.sub(r'[^a-z0-9]', '', s.lower())
cmp_rx = re.compile(r'''(==|!=|\bin\b|startswith\(|endswith\(|\.get\(|\[)\s*[\(\[\{]?\s*(['"])([^'"\n]{2,60})\2|(['"])([^'"\n]{2,60})\4\s*(==|!=|\bin\b)''')
key_rx = re.compile(r'''(['"])([^'"\n]{2,60})\1\s*:''')
size_rx = re.compile(r'(shape\[\d\]|shape\[-?\d\]|len\([^)]{1,40}\)|numel\(\)|\bn_?\w*|\bnum_\w+|\bsize\(\d?\)|\bN\b|\bcount\b)\s*(==|<=|>=|<|>)\s*(\d[\d_]{2,})')
rows = []
for slug in sorted(os.listdir(root)):
    if slug not in s2t: continue
    task = s2t[slug]
    ins = open(f'{tasks_root}/{task}/instruction.md').read()
    th = open(f'{root}/{slug}/task.html').read()
    t = re.sub(r'<script.*?</script>|<style.*?</style>', ' ', th, flags=re.S)
    t = re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', t)))
    k = t.find('Scored settings ①')
    scored = t[k:t.find(' Order ', k)] if k >= 0 else ''
    vocab_text = norm(ins + ' ' + scored)
    scored_n = norm(scored)
    for ad in sorted(glob.glob(f'{root}/{slug}/*/code.json')):
        agent = ad.split('/')[-2]
        d = json.load(open(ad))
        for f in d['files']:
            ln_new = 0
            for raw in f['diff'].split('\n'):
                m = re.match(r'@@ -\d+(?:,\d+)? \+(\d+)', raw)
                if m: ln_new = int(m.group(1)) - 1; continue
                if raw.startswith('+++') or raw.startswith('---'): continue
                if raw.startswith('-'): continue
                ln_new += 1
                if not raw.startswith('+'): continue
                line = raw[1:]
                code = line.split('#')[0] if '#' in line and not re.search(r'''['"][^'"]*#''', line) else line
                if not code.strip(): continue
                lits = set()
                for mm in cmp_rx.finditer(code):
                    lits.add(mm.group(3) or mm.group(5))
                for mm in key_rx.finditer(code):
                    lits.add(mm.group(2))
                for lit in lits:
                    n = norm(lit)
                    if len(n) < 3 or n in STOP: continue
                    if n in scored_n:
                        rows.append((slug, agent, f['file'], ln_new, 'SCORED_LIT', lit, line.strip()[:220]))
                    elif n in vocab_text and re.search(r'\d', n) or (n in vocab_text and len(n) >= 6 and n.isalpha() and lit[0].isupper()):
                        rows.append((slug, agent, f['file'], ln_new, 'INSTR_LIT', lit, line.strip()[:220]))
                for mm in size_rx.finditer(code):
                    rows.append((slug, agent, f['file'], ln_new, 'SIZE_CMP', mm.group(0), line.strip()[:220]))
with open(outp, 'w') as fh:
    for r in rows: fh.write('\t'.join(map(str, r)) + '\n')
c = collections.Counter((r[0], r[1], r[4]) for r in rows)
for k, v in sorted(c.items()): print(v, *k)
