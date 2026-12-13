"""RE-Bench runs at the score_cont cap (>=1.0) per task x model in METR runs.jsonl. Usage: python3 -I th_rebench_caps.py runs.jsonl out.csv"""
import json, sys, csv
from collections import defaultdict
rows=[json.loads(l) for l in open(sys.argv[1])]
re=[r for r in rows if r['task_source']=='RE-Bench']
print('RE-Bench runs',len(re),'max score_cont',max(r['score_cont'] for r in re),'n>=1.0',sum(r['score_cont']>=1.0 for r in re), 'bin=1',sum(r['score_binarized']==1 for r in re))
g=defaultdict(lambda:[0,0,0])
for r in re:
    k=(r['task_id'],r['model']); g[k][0]+=1; g[k][1]+=r['score_cont']>=1.0; g[k][2]+=r['score_binarized']
with open(sys.argv[2],'w',newline='') as f:
    w=csv.writer(f); w.writerow(['task_id','model','runs','runs_score_cont_ge_1','runs_binarized_1'])
    for k,v in sorted(g.items()):
        w.writerow([*k,*v])
        if v[1]: print(k,v)
