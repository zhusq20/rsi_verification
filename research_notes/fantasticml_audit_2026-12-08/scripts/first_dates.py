import json, sys, re
# usage: first_dates.py events.jsonl agent
ev, agent = sys.argv[1:3]
rx = re.compile(r'\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) (Nov|Dec|Oct) +(\d+) (\d\d:\d\d)')
rx2 = re.compile(r'\b(Nov|Dec|Oct) +(\d+) (\d\d:\d\d)')
first = {}
with open(ev) as f:
    for line in f:
        e = json.loads(line)
        if e.get('agent') != agent or e['task'] in first:
            continue
        s = e.get('output') or ''
        if not isinstance(s, str): s = json.dumps(s)
        m = rx.search(s) or rx2.search(s)
        if m:
            first[e['task']] = (e['i'], ' '.join(m.groups()))
for t, v in sorted(first.items(), key=lambda kv: (kv[1][1].split()[0], int(kv[1][1].split()[1]))):
    print(f"{v[1]:>14}  step {v[0]:>4}  {t}")
