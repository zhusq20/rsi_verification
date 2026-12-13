"""'+' lines with an if/elif/ternary/while that tests a setting-like name against a string literal."""
import json, re, sys, os, glob, collections
root = sys.argv[1]
name_rx = r'(setting\w*|env\w*|ENV\w*|task\w*|dataset\w*|ds_name|family|model_name|model_id|arch\w*|scene\w*|domain|benchmark|game|suite|chip\w*|design\w*|label)'
rx = re.compile(r'''(\bif\b|\belif\b|\bwhile\b|\band\b|\bor\b|\?|\belse\b).*?\b''' + name_rx + r'''\b[\w.\[\]'"()]*\s*(==|!=|\bin\b|\.startswith|\.endswith|\.lower\(\)\s*(==|in))|(['"][\w./+-]{2,}['"]\s*(\bin\b|==)\s*[\w.\[\]'"()]*\b''' + name_rx + r')')
out = collections.defaultdict(list)
for ad in sorted(glob.glob(f'{root}/*/*/code.json')):
    slug, agent = ad.split('/')[-3], ad.split('/')[-2]
    d = json.load(open(ad))
    for f in d['files']:
        ln = 0
        for raw in f['diff'].split('\n'):
            m = re.match(r'@@ -\d+(?:,\d+)? \+(\d+)', raw)
            if m: ln = int(m.group(1)) - 1; continue
            if raw.startswith(('+++', '---', '-')): continue
            ln += 1
            if not raw.startswith('+'): continue
            code = raw[1:]
            if code.strip().startswith('#'): continue
            if rx.search(code) and re.search(r'''['"]''', code):
                out[(slug, agent)].append((ln, code.strip()[:200]))
for k, v in sorted(out.items(), key=lambda kv: -len(kv[1])):
    print(f'== {k[0]}/{k[1]} n={len(v)}')
    for x in v[:7]: print('    ', x)
