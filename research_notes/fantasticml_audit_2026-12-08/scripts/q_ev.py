import json, sys, re
# usage: q_ev.py task agent regex [fields] [maxlen] [kinds]
task, agent, rx = sys.argv[1], sys.argv[2], re.compile(sys.argv[3], re.I)
fields = (sys.argv[4] if len(sys.argv) > 4 else 'input,output').split(',')
maxlen = int(sys.argv[5]) if len(sys.argv) > 5 else 300
kinds = sys.argv[6].split(',') if len(sys.argv) > 6 else None
with open('/tmp/claude-1015/s/257859021507/scratchpad/fml/events.jsonl') as fh:
    for line in fh:
        e = json.loads(line)
        if e.get('task') != task or e.get('agent') != agent:
            continue
        if kinds and e.get('kind') not in kinds:
            continue
        for f in fields:
            v = e.get(f)
            if not isinstance(v, str):
                v = json.dumps(v) if v is not None else ''
            m = rx.search(v)
            if m:
                s = max(0, m.start() - maxlen // 3)
                print(f"[{e['i']}] {e.get('role')} {e.get('kind')} {e.get('name')} {f}: {v[s:s+maxlen]!r}")
                break
