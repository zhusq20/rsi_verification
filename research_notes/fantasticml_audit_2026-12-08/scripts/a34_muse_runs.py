import json,re
rx=re.compile(r'(RESULT \S+ d\d+ frac=[\d.]+ seed=\d+[^\n]{0,160}|VAL \S+ overall=[\d.]+)')
with open('/tmp/claude-1015/s/257859021507/scratchpad/fml/events.jsonl') as f:
    for line in f:
        e=json.loads(line)
        if e.get('task')!='cross-layer-information-reuse' or e.get('agent')!='muse-wonder-full': continue
        s=e.get('output') or ''
        if not isinstance(s,str): s=json.dumps(s)
        seen=set()
        for m in rx.finditer(s):
            t=m.group(1)
            if t in seen: continue
            seen.add(t); print(e['i'],t[:170])
