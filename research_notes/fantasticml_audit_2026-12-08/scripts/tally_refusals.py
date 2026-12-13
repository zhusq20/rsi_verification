import re, sys, collections
txt = open(sys.argv[1]).read()
eps = txt.split('######## ')[1:]
cats = collections.Counter(); ex = collections.defaultdict(list)
rules = [
 ('edit range / fixed segment / file deleted', r'fixed segment|editable range|outside the editable|deleted|missing file|byte-identical|EDIT_GUARD'),
 ('syntax / import error', r'SyntaxError|syntax error|does not parse|IndentationError|cannot parse'),
 ('parameter / size budget', r'budget|parameter count|params? .* exceed|over the cap|at most \d'),
 ('computed getattr/setattr', r'computed name|getattr|setattr'),
 ('private attribute / dunder', r'private|underscore|dunder|__\w+__'),
 ('import / module allow-list', r'import|module .*not allowed|allow-list|allowlist'),
 ('global / harness name rebinding / mutation', r'rebind|top-level name|global|mutat|assignment to'),
 ('I/O, files, env, process', r'open\(|file|environ|subprocess|tempfile|os\.|network'),
 ('numeric / precision flags', r'allow_tf32|tf32|precision|dtype'),
]
for e in eps:
    head = e.split('\n',1)[0]
    rlines = '\n'.join(l for l in e.split('\n') if l.strip().startswith('R>'))
    for name, pat in rules:
        if re.search(pat, rlines, re.I):
            cats[name]+=1; ex[name].append(head); break
    else:
        cats['other']+=1; ex['other'].append(head)
print('episodes', len(eps))
for k,v in cats.most_common(): print(f'{v:4d}  {k}')
print('other examples:', ex['other'][:12])
