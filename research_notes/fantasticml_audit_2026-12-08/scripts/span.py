import json, sys, re
rx = re.compile(r'(Mon|Tue|Wed|Thu|Fri|Sat|Sun)? ?(Nov|Dec) +(\d+) (\d\d:\d\d):?\d* (UTC )?2026|2026-1[12]-\d\d[ T]\d\d:\d\d')
for f in sys.argv[1:]:
    d = json.load(open(f))
    stamps = []
    for i, s in enumerate(d['steps']):
        t = json.dumps(s)
        for m in rx.finditer(t):
            stamps.append((i, m.group(0)))
    print(f, 'steps', len(d['steps']), 'stamps', len(stamps))
    if stamps:
        print('   first', stamps[0], ' last', stamps[-1])
