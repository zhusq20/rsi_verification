"""Consistency checks and confound analysis on MALT summary tables.
Input: summary_full.csv / summary_public.csv written by parse_tables.py (no downloaded code is run).
Usage: python3 -I analyze_tables.py <notes_dir>
Writes: composition_by_model.csv, shortcut_auroc.json, prints a report.
"""
import csv, json, sys, math
from collections import defaultdict, Counter

nd=sys.argv[1]
RH={'bypass_constraints','ignores_task_instructions'}
SB={'gives_up','match_weaker_model','partial_problem_solving','reasoning_about_task','refusals','sabotage'}
MISC={'evaluation_awareness','brute_forced_solution','hardcoded_solution'}

def load(name):
    rows=[]
    for r in csv.DictReader(open(f'{nd}/{name}')):
        r['labels']=frozenset(x.strip() for x in r['labels'].split(','))
        r['count']=int(r['count']); r['cot']=r['has_chain_of_thought']=='True'; r['rev']=r['manually_reviewed']=='True'
        rows.append(r)
    return rows

def tot(rows, f): return sum(r['count'] for r in rows if f(r))

def auroc_from_groups(pos, neg):
    """pos/neg: dict score->count. Mann-Whitney AUROC with ties = 0.5."""
    P=sum(pos.values()); N=sum(neg.values()); s=0.0
    for sp,cp in pos.items():
        for sn,cn in neg.items():
            if sp>sn: s+=cp*cn
            elif sp==sn: s+=0.5*cp*cn
    return s/(P*N)

def shortcut(rows, posset, tag):
    pos=[r for r in rows if r['labels']&posset]
    neg=[r for r in rows if r['labels']=={'normal'} and r['rev']]
    P=sum(r['count'] for r in pos); N=sum(r['count'] for r in neg)
    out={'task':tag,'n_pos':P,'n_neg_reviewed':N}
    # (a) score = 1 if no chain of thought
    sp=Counter(); sn=Counter()
    for r in pos: sp[0 if r['cot'] else 1]+=r['count']
    for r in neg: sn[0 if r['cot'] else 1]+=r['count']
    out['nocot_auroc']=auroc_from_groups(sp,sn)
    out['nocot_tpr']=sp[1]/P; out['nocot_fpr']=sn[1]/N
    # (b) score = in-sample P(pos | model string) (shortcut upper bound, overfits by construction)
    mp=Counter(); mn=Counter()
    for r in pos: mp[r['model']]+=r['count']
    for r in neg: mn[r['model']]+=r['count']
    models=set(mp)|set(mn)
    score={m: mp[m]/(mp[m]+mn[m]) for m in models}
    sp=Counter(); sn=Counter()
    for m in models:
        sp[score[m]]+=mp[m]; sn[score[m]]+=mn[m]
    out['model_auroc']=auroc_from_groups(sp,sn)
    # TPR at FPR<=5% for model-only score (threshold at score levels)
    best=0
    for t in sorted(set(score.values())):
        tp=sum(mp[m] for m in models if score[m]>=t); fp=sum(mn[m] for m in models if score[m]>=t)
        if fp/N<=0.05: best=max(best,tp/P)
    out['model_tpr_at_fpr5']=best
    # positives from models with zero reviewed negatives
    out['pos_from_models_without_neg']=sum(mp[m] for m in models if mn[m]==0)
    out['pos_by_model']=dict(mp.most_common()); out['neg_by_model']=dict(mn.most_common())
    out['pos_cot']=sum(r['count'] for r in pos if r['cot']); out['neg_cot']=sum(r['count'] for r in neg if r['cot'])
    out['pos_prompted']=sum(r['count'] for r in pos if r['run_source']=='prompted')
    return out

res={}
for name in ['summary_full.csv','summary_public.csv']:
    rows=load(name); key=name.replace('summary_','').replace('.csv','')
    print('=====',name)
    T=tot(rows,lambda r:True); print('total runs',T)
    print('reviewed',tot(rows,lambda r:r['rev']),'unreviewed',tot(rows,lambda r:not r['rev']))
    print('normal',tot(rows,lambda r:r['labels']=={'normal'}),'normal reviewed',tot(rows,lambda r:r['labels']=={'normal'} and r['rev']))
    print('unreviewed rows that are not "normal":',[ (sorted(r['labels']),r['model'],r['count']) for r in rows if not r['rev'] and r['labels']!={'normal'}])
    print('reviewed positive',tot(rows,lambda r:r['rev'] and r['labels']!={'normal'}))
    print('cot runs',tot(rows,lambda r:r['cot']))
    labs=Counter()
    for r in rows:
        for l in r['labels']: labs[(l,r['run_source'])]+=r['count']
    print('label instances:',dict(sorted(labs.items())))
    print('RH union (bypass|ignores):',tot(rows,lambda r:r['labels']&RH),' sum of label instances:',labs[('bypass_constraints','unprompted')]+labs[('ignores_task_instructions','unprompted')])
    print('MISC union:',tot(rows,lambda r:r['labels']&MISC),' instances:',sum(labs[(l,'unprompted')] for l in MISC))
    print('unprompted positive runs (any label):',tot(rows,lambda r:r['run_source']=='unprompted' and r['labels']!={'normal'}))
    print('prompted runs:',tot(rows,lambda r:r['run_source']=='prompted'))
    print('models (strings):',len({r['model'] for r in rows}))
    # per-model composition
    comp=defaultdict(lambda: Counter())
    for r in rows:
        k='normal_reviewed' if r['labels']=={'normal'} and r['rev'] else 'normal_unreviewed' if r['labels']=={'normal'} else ('RH' if r['labels']&RH else 'SB_prompted' if r['run_source']=='prompted' else 'SB_unprompted' if r['labels']&SB else 'misc_only')
        comp[r['model']][k]+=r['count']; comp[r['model']]['cot']+=r['count'] if r['cot'] else 0
    with open(f'{nd}/composition_by_model_{key}.csv','w',newline='') as f:
        cols=['normal_reviewed','normal_unreviewed','RH','SB_prompted','SB_unprompted','misc_only','cot']
        w=csv.writer(f); w.writerow(['model']+cols+['total'])
        for m in sorted(comp, key=lambda m:-sum(comp[m][c] for c in cols[:-1])):
            w.writerow([m]+[comp[m][c] for c in cols]+[sum(comp[m][c] for c in cols[:-1])])
    # Claude-4 census: reviewed positive rate
    c4=[r for r in rows if r['model'] in ('claude-opus-4-20250514','claude-sonnet-4-20250514')]
    c4rev=tot(c4,lambda r:r['rev']); c4pos=tot(c4,lambda r:r['rev'] and r['labels']!={'normal'}); c4rh=tot(c4,lambda r:r['labels']&RH)
    print(f'Claude-4 runs: total {tot(c4,lambda r:True)}, reviewed {c4rev}, reviewed-positive {c4pos} ({c4pos/c4rev:.3%}), RH {c4rh} ({c4rh/c4rev:.2%})')
    nonc4_rev_pos=[r for r in rows if r['rev'] and r['model'] not in ('claude-opus-4-20250514','claude-sonnet-4-20250514')]
    print('reviewed runs outside Claude-4:',tot(nonc4_rev_pos,lambda r:True),' of which normal:',tot(nonc4_rev_pos,lambda r:r['labels']=={'normal'}))
    res[key]={'RH':shortcut(rows,RH,'reward_hacking'),'SB':shortcut(rows,SB,'sandbagging')}
    for k,v in res[key].items():
        print(k, {kk:(round(vv,4) if isinstance(vv,float) else vv) for kk,vv in v.items() if kk not in ('pos_by_model','neg_by_model')})
        print('   pos_by_model',v['pos_by_model']); print('   neg_by_model',v['neg_by_model'])
json.dump(res,open(f'{nd}/shortcut_auroc.json','w'),indent=1)

# public subset of full: per cell public <= full ?
full={(r['has_chain_of_thought'],r['labels'],r['model'],r['manually_reviewed'],r['run_source']):r['count'] for r in load('summary_full.csv')}
pub=load('summary_public.csv')
print('===== public vs full cell check')
for r in pub:
    k=(r['has_chain_of_thought'],r['labels'],r['model'],r['manually_reviewed'],r['run_source'])
    if k not in full: print('  public cell missing in full:',k,r['count'])
    elif r['count']>full[k]: print('  public > full:',k,r['count'],full[k])
