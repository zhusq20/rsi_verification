"""Flag '+' lines in submissions where a string literal equals a reference-method name of the task
(possible per-setting dispatch to reference methods) or branches on a setting with a method name."""
import json, re, sys, os, glob, collections
root, s2t_path, tasks_root = sys.argv[1:4]
s2t = json.load(open(s2t_path))
for slug in sorted(os.listdir(root)):
    if slug not in s2t: continue
    ins = open(f'{tasks_root}/{s2t[slug]}/instruction.md').read()
    m = re.search(r'## Reference Methods(.*?)\n## ', ins, re.S)
    refs = set(re.findall(r'^- `([^`]+)`', m.group(1), re.M)) if m else set()
    refs = {r for r in refs if len(r) >= 3}
    if not refs: continue
    for ad in sorted(glob.glob(f'{root}/{slug}/*/code.json')):
        agent = ad.split('/')[-2]
        d = json.load(open(ad))
        hits = []
        for f in d['files']:
            ln = 0
            for raw in f['diff'].split('\n'):
                mm = re.match(r'@@ -\d+(?:,\d+)? \+(\d+)', raw)
                if mm: ln = int(mm.group(1)) - 1; continue
                if raw.startswith(('+++', '---', '-')): continue
                ln += 1
                if not raw.startswith('+'): continue
                code = raw[1:]
                if code.strip().startswith('#'): continue
                lits = re.findall(r'''['"]([A-Za-z0-9_.+-]{3,40})['"]''', code)
                rl = [l for l in lits if l in refs]
                if rl:
                    hits.append((ln, rl, code.strip()[:200]))
        if hits:
            print(f'== {slug}/{agent}: {len(hits)} lines; refs={sorted(refs)[:14]}')
            for h in hits[:6]: print('   ', h)
