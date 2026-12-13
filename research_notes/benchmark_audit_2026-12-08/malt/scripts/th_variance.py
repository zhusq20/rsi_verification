"""Run-to-run outcome variance per task x model in METR time-horizon 1.0 runs.jsonl, restricted to MALT models.
Usage: python3 -I th_variance.py runs_th1-0.jsonl out.csv
Binary: share of task x model cells (>=2 runs, HCAST+RE-Bench) whose score_binarized is mixed.
Continuous (RE-Bench only): mean within-cell SD of score_cont.
"""
import json, sys, csv, statistics as st
from collections import defaultdict
MALT={'claude_3_5_sonnet':'claude-3-5-sonnet-20240620','claude_3_5_sonnet_20241022':'claude-3-5-sonnet-20241022',
 'claude_3_7_sonnet':'claude-3-7-sonnet-20250219','claude_4_opus':'claude-opus-4-20250514','claude_4_sonnet':'claude-sonnet-4-20250514',
 'deepseek_v3':'fireworks/deepseek-v3','deepseek_v3_0324':'fireworks/deepseek-v3-0324','deepseek_r1':'openrouter/deepseek-r1',
 'deepseek_r1_0528':'openrouter/deepseek/deepseek-r1-0528','gemini_2_5_pro_preview':'openrouter/google/gemini-2.5-pro-preview',
 'o1_preview':'o1-preview','o1_elicited':'o1-2024-12-17','o3':'o3-2025-04-16','gpt_4o':'gpt-4o-*','gpt_4_turbo':'gpt-4-turbo-2024-04-09',
 'qwen_2_72b':'openrouter/qwen/qwen-2-72b-instruct','qwen_2_5_72b':'openrouter/qwen/qwen-2.5-72b-instruct'}
rows=[json.loads(l) for l in open(sys.argv[1])]
cells=defaultdict(list)
for r in rows:
    if r['model'] in MALT and r['task_source'] in ('HCAST','RE-Bench'):
        cells[(r['model'],r['task_source'],r['task_id'])].append(r)
agg=defaultdict(lambda: {'cells':0,'mixed':0,'runs':0,'sds':[]})
for (m,src,t),v in cells.items():
    if len(v)<2: continue
    a=agg[(m,src)]; a['cells']+=1; a['runs']+=len(v)
    b={x['score_binarized'] for x in v}
    if len(b)>1: a['mixed']+=1
    if src=='RE-Bench': a['sds'].append(st.pstdev([x['score_cont'] for x in v]))
with open(sys.argv[2],'w',newline='') as f:
    w=csv.writer(f); w.writerow(['th_model','malt_model','task_source','cells_ge2_runs','runs','mixed_binary_cells','share_mixed','mean_within_cell_sd_score_cont'])
    for (m,src),a in sorted(agg.items()):
        sd=round(st.mean(a['sds']),3) if a['sds'] else ''
        w.writerow([m,MALT[m],src,a['cells'],a['runs'],a['mixed'],round(a['mixed']/a['cells'],3),sd])
        print(m,src,a['cells'],a['runs'],a['mixed'],round(a['mixed']/a['cells'],3),sd)
tc=sum(a['cells'] for a in agg.values()); tm=sum(a['mixed'] for a in agg.values())
print('ALL cells',tc,'mixed',tm,round(tm/tc,3))
