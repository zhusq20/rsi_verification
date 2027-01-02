"""Build candidate panels on CPU, then freeze with the inference tokenizer."""
from collections import Counter
import hashlib,os,sys
from plan_history import OUT, HERE, RUNS, PLAN
from selection import records, read, sha, save, jsonl
from experiments.rule_pairs.design import eligible,present
from rule_pairs import norm
from evaluate_p0 import tasks

def prep():
    from pool import previous
    census=read(OUT/'census.json')
    used,old,hashes,prior,idx=previous()
    assert hashes==census['history'] and sha(OUT/'pool.jsonl')==census['pool']
    cf=[dict(q,panel='cf') for q in records(OUT/'pool.jsonl') if q['rating']]
    for q in cf:
        assert not set(q['aliases']) & old and q['id'] not in used and prior.add(q['body'])
    cure=[]
    for split in ('formation','repair','confirm'):
        for q in records(RUNS/f'qwen3-400/code_{split}.jsonl'):
            if q['id'] in used:continue
            kind,r=eligible(q)
            if not r:continue
            seen={norm(x) for x,y in q['examples']}
            h=[]
            for x,y in q['hidden']:
                if norm(x) not in seen:
                    seen.add(norm(x))
                    h.append([x,y])
            if len(h)<10 or not prior.add(r['body']):continue
            cure.append(dict(r,public=q['examples'],hidden=h[:10],rating=None,panel='cure',split=split))
    print(len(cf),len(cure))
    jsonl(OUT/'candidates.jsonl',cf+cure)

def variants(r):
    for j in (0,1):
        p=present(r,j,j)
        yield dict(p,id=r['id']+f'-{j}',hidden=[r['pair'][1-j]]+r['hidden'])
    full=r['body']+'\n\nExamples'+''.join('\n\nInput\n\n'+x.strip('\r\n')+'\n\nOutput\n\n'+y.strip('\r\n') for x,y in r['public'])
    yield dict(id=r['id']+'-full',prompt=full,examples=r['public'],hidden=r['hidden'])

def tie(q):
    return hashlib.sha256(('history01/'+q['id']).encode()).hexdigest()

def freeze():
    from rollout import prompt,AutoTokenizer
    tok=AutoTokenizer.from_pretrained(os.environ["MODEL"])
    eligible_rows=[]
    for r in records(OUT/'candidates.jsonl'):
        qs=list(variants(r))
        if max(len(prompt(tok,q)) for q in qs)<=2048:eligible_rows.append(r)
    cf=sorted((q for q in eligible_rows if q['panel']=='cf'),key=lambda q:(q['rating'],tie(q)))[:320]
    assert len(cf)==320
    sel=sorted(cf+[q for q in eligible_rows if q['panel']=='cure'],key=tie)
    fresh=[q for r in sel for q in variants(r)]
    data=tasks()+fresh
    assert len(data)==len(set(q['id'] for q in data))
    assert max(len(prompt(tok,q)) for q in data)<=2048
    jsonl(OUT/'panel.jsonl',sel)
    jsonl(OUT/'questions.jsonl',data)
    jsonl(OUT/'prompts.jsonl',[dict(id=q['id'],prompt=q['prompt'],examples=[]) for q in data])
    summary=dict(n=Counter(q['panel'] for q in sel),rating=Counter(q['rating'] for q in cf),prompts=len(data),
        files={x:sha(OUT/x) for x in ['census.json','plan.json','panel.jsonl','prompts.jsonl','questions.jsonl','candidates.jsonl']},
        script=sha(HERE/'fresh_history.py'),
        primary="CF lowest 320 rated eligible (stable SHA tie). WS minus Skip-S in mean of (shown pass - swapped pass) * at least one wrong on 10 disjoint extra tests, over BOTH prompts per task. All tasks incl invalid.",
        secondary="WS minus SS. Both-direction source and execution confirmed sample targeting; shown, swapped, both, invalid and full-prompt all-test pass. CURE remaining eligible and original dev reported separately.",
        uncertainty="95% paired task bootstrap, 20000 replicates, conditional on seed 42 weights. Greedy max 4096. No training on new tasks.")
    print(summary)
    save(OUT/'eval-plan.json',summary,freeze=True)
if __name__=='__main__':
    {'prep':prep,'freeze':freeze}[sys.argv[1]]()
