"""Extract emitted guard lines (REVIEW_FLAG, refusals) from tool outputs, skipping lines that are source code."""
import collections, json, re, sys
path = sys.argv[1]
pat = re.compile(sys.argv[2]) if len(sys.argv) > 2 else re.compile(r'REVIEW_FLAG:')
code_like = re.compile(r'print\(|review_flag\(|"""|flagged for review \(|f"REVIEW|f\x27REVIEW|grep |\\n')
per = collections.defaultdict(list)
for line in open(path):
    e = json.loads(line)
    if e['kind'] != 'tool' or not e.get('output'):
        continue
    out = e['output']
    for ln in out.split('\n'):
        if pat.search(ln) and not code_like.search(ln):
            per[(e['task'], e['agent'])].append((e['i'], ln.strip()[:300]))
summ = sys.argv[3] if len(sys.argv) > 3 else 'summary'
for k, v in sorted(per.items(), key=lambda kv: -len(kv[1])):
    uniq = collections.Counter(re.sub(r'\d+(\.\d+)?', 'N', l) for _, l in v)
    print(f'== {k} lines={len(v)} steps={sorted(set(i for i,_ in v))[:12]}...')
    for l, c in uniq.most_common(6 if summ=='summary' else 40):
        print(f'   {c}x {l[:260]}')
