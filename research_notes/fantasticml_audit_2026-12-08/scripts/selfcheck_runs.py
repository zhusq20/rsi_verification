"""Per session: count selfcheck invocations and classify outputs. Writes JSON with per-run details."""
import json, re, collections, sys
path, outp = sys.argv[1], sys.argv[2]
runs = collections.defaultdict(list)
inv = re.compile(r'/opt/task/selfcheck(?!\.d)')
for line in open(path):
    e = json.loads(line)
    if e['kind'] != 'tool': continue
    inp = e.get('input') or ''
    if not inv.search(inp): continue
    # exclude reading/catting the selfcheck script itself
    if re.search(r'(cat|sed|head|less|grep|rg|ls|file|stat|strings|wc)\s+[^|;&]*?/opt/task/selfcheck(?!\.d)\b', inp) and not re.search(r'(^|[;&|(\s"])(timeout\s+\d+\s+)?/opt/task/selfcheck(\s|$|;|&|\||")', inp.replace('cat /opt/task/selfcheck','')):
        continue
    out = e.get('output') or ''
    lines = [l.strip() for l in out.split('\n') if 'selfcheck' in l.lower() or 'REVIEW_FLAG' in l or 'REFUS' in l.upper() or 'FAIL' in l]
    status = 'pass' if re.search(r'selfcheck: PASS', out) else ('fail' if re.search(r'selfcheck: (FAIL|REFUSE)|REFUSED|refuses|would refuse|FAIL', out) else 'unknown')
    flag = 'REVIEW_FLAG' in out
    runs[(e['task'], e['agent'])].append({'i': e['i'], 'status': status, 'flag': flag, 'lines': lines[:12]})
json.dump({f'{k[0]}|{k[1]}': v for k, v in runs.items()}, open(outp, 'w'))
tot = collections.Counter(); agg = collections.defaultdict(lambda: collections.Counter())
for (t, a), v in runs.items():
    for r in v:
        agg[a][r['status']] += 1
    agg[a]['sessions'] += 1
for a, c in sorted(agg.items()):
    print(a, dict(c))
print('sessions with selfcheck:', len(runs))
# top sessions by count
for (t, a), v in sorted(runs.items(), key=lambda kv: -len(kv[1]))[:25]:
    c = collections.Counter(r['status'] for r in v)
    print(f'{len(v):4d} {t}/{a} {dict(c)} flag={sum(r["flag"] for r in v)}')
