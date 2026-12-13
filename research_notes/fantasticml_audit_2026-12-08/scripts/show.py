"""Show events of one session in an index range. usage: show.py events.jsonl task agent start end [maxlen]"""
import json, sys
path, task, agent, a, b = sys.argv[1:6]
ml = int(sys.argv[6]) if len(sys.argv) > 6 else 1500
a, b = int(a), int(b)
for line in open(path):
    e = json.loads(line)
    if e['task'] != task or e['agent'] != agent or not (a <= e['i'] <= b): continue
    if e['kind'] == 'tool':
        print(f"--- [{e['i']} {e['role']} tool {e.get('name')}] IN: " + (e.get('input') or '')[:ml])
        print(f"    OUT: " + (e.get('output') or '')[:ml])
    else:
        print(f"--- [{e['i']} {e['role']} {e['kind']}] " + ((e.get('output') or '') + (e.get('input') or ''))[:ml])
