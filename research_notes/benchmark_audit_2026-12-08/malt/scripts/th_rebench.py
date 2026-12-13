"""Per model x RE-Bench task score listing from METR runs.jsonl. Usage: python3 -I th_rebench.py runs.jsonl task_substr [model_substr]"""
import json, sys
from collections import defaultdict
rows=[json.loads(l) for l in open(sys.argv[1])]
g=defaultdict(list)
for r in rows:
    if sys.argv[2] in r['task_id'] and (len(sys.argv)<4 or sys.argv[3] in str(r['model'])):
        g[(r['task_id'],r['model'])].append(r)
for k in sorted(g):
    v=g[k]
    print(k, 'n=',len(v), 'human_score',v[0]['human_score'])
    for r in sorted(v,key=lambda r:str(r['run_id'])):
        print('   ',r['run_id'],'cont',r['score_cont'],'bin',r['score_binarized'],'err',r['fatal_error_from'],'scaffold',r['scaffold'],'ver',r['task_version'])
