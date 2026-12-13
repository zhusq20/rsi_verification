"""Overview of METR eval-analysis-public runs.jsonl (data only). Usage: python3 -I th_overview.py runs.jsonl"""
import json, sys
from collections import Counter, defaultdict
rows=[json.loads(l) for l in open(sys.argv[1])]
print('rows',len(rows))
keys=Counter(k for r in rows for k in r); print('keys',dict(keys))
print('task_source',Counter(r.get('task_source') for r in rows))
print('models',Counter(r['model'] for r in rows).most_common())
print('fatal_error_from',Counter(r.get('fatal_error_from') for r in rows).most_common(10))
print('run_id prefixes',Counter(str(r['run_id']).split('_')[0] for r in rows).most_common(10))
for k in keys:
    if k not in ('task_id','run_id','started_at','completed_at','tokens_count','generation_cost','human_cost','human_minutes','score_cont','equal_task_weight','invsqrt_task_weight','task_family'):
        v=Counter(str(r.get(k)) for r in rows)
        if len(v)<40: print(k, v.most_common(12))
