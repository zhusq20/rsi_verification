"""Candidate census. Only task descriptions, metadata, sample IO and test columns."""
from collections import Counter
from itertools import combinations
import random
import sys
import re
from pathlib import Path

from plan_history import HERE, OUT, WS
from freeze import RUNS
from selection import jsonl, read, save, sha
import codecontests_source as dm
import pyarrow.parquet as pq

sys.path.extend(str(HERE.parent/n) for n in ['independent_eval','hidden_confirm','boundary_rl'])
from census import history,load,Prior,CF,body
from panel import metadata,OMIT
from rule_pairs import norm

SELECTION_SEED=20270102
def cached(path,a,b,f):
    assert f.stat().st_size==b-a
    return f.read_bytes()

def previous():
    used,old,hashes=history()
    prior=Prior()
    for path in list(hashes)+['rule-pairs-400/original.jsonl','independent-42-01/prompts.json','independent-cure-42-01/prompts.json']:
        for row in load(RUNS/path):
            used.add(row['id'])
            prior.add(row.get('body') or row['prompt'],True)
        hashes[path]=sha(RUNS/path)
    for row in read(RUNS/'independent-42-01/provenance.json'):
        if row.get("cf_id"):old.add(row['cf_id'])
    idx=metadata()
    for cid in list(old):
        info=idx[cid]
        old.update([info['id']]+(info["aliases"] or []))
    return used,old,hashes,prior,idx

def cf_id(name):
    match=re.match(r"^(\d+)_([A-Za-z]\d*)\.",name)
    return "/".join(match.groups()) if match else None

def source_rows():
    dm.retrieve=cached
    for j,file in enumerate(dm.source_files()):
        if not file['path'].startswith('data/train-'):continue
        rows=dm.read_shard(j,file,['name','description','public_tests'])
        private=dm.read_shard(j,file,['private_tests'])
        for i,(row,h) in enumerate(zip(rows,private,strict=True)):
            def io(group):
                return list(zip(group["input"],group["output"],strict=True))
            yield f"dm-{j}-{i}",row["name"],cf_id(row["name"]),body(row["description"]),io(row["public_tests"]),io(h["private_tests"])
    cols=['id','title','description','input_format','output_format','examples','official_tests','tags']
    for file in sorted(CF.glob('*.parquet')):
        for b in pq.ParquetFile(file).iter_batches(32,columns=cols,use_threads=False):
            for row in b.to_pylist():
                if 'interactive' in (row["tags"] or []) or not all(row[k] for k in cols[2:7]):continue
                def io_cf(items):
                    return [(t['input'] or '',t['output'] or '') for t in items]
                q=row['description'].strip()+'\n\nInput\n\n'+row['input_format'].strip()+'\n\nOutput\n\n'+row['output_format'].strip()
                yield 'cf-'+row['id'].replace('/','-'),row['title'],row['id'],q,io_cf(row['examples']),io_cf(row['official_tests'])

def choose(qid,name,cid,desc,examples,tests):
    if len(desc)>5500 or len(desc)<85 or not 1<=len(examples)<=10:return 'size'
    if re.search(r'(?i)\b(interactive|picture|figure|illustration|diagram|pictured|examples?|samples?|sampleinput|sampleoutput)\b|https?://|\.png|<img|<image|\[image|[а-яА-Я]',desc):return 'statement'
    tail=re.split(r'(?im)^Output\s*:?\s*$',desc)[-1]
    if re.search(r'(?i)\b(any|arbitrary|construct|possible answers|multiple answers|multiple solutions|different solutions|case.insensitive|regardless of|lowercase or uppercase|upper or lower|absolute error|relative error|real number|precision|decimal|rounding|tolerance|floating|one of|instead of|acceptable|equally|in any order)\b',tail):return 'output'
    if any(not x.strip() or not y.strip() or max(len(x),len(y))>1300 for x,y in examples):return 'public'
    def tidy(x):return x.replace('\r\n','\n').strip('\n')+'\n'
    public=[[tidy(x),tidy(y)] for x,y in examples]
    seen={norm(x):norm(y) for x,y in public}
    if len(seen)!=len(public) or any(len(norm(x))>4 and norm(x) in norm(desc) for x,y in public):return 'public'
    if any(re.search(r'\d\.\d',y) for x,y in public):return 'decimal'
    candidates=[]
    for k,(x,y) in enumerate(tests):
        if not x or not y or max(len(x),len(y))>4500:continue
        nx,ny=norm(x),norm(y)
        if not nx or not ny:continue
        if nx in seen:
            if seen[nx]!=ny:return 'conflict'
            continue
        seen[nx]=ny
        if re.search(r'\d\.\d',y):return 'decimal'
        candidates.append((k,[tidy(x),tidy(y)]))
    if len(candidates)<10:return 'few'
    pairs=[(a,b) for a,b in combinations(public,2) if norm(a[1])!=norm(b[1])]
    if not pairs:return 'no_pair'
    pair=min(pairs,key=lambda ab:sum(abs(len(norm(x))-len(norm(y))) for x,y in zip(*ab)))
    rng=random.Random(str(SELECTION_SEED)+qid)
    selected=rng.sample(candidates,10)
    if len({norm(y) for k,(x,y) in selected})<2:return 'constant'
    return dict(id=qid,name=name,cf_id=cid,body=desc,pair=list(pair),public=public,hidden=[xy for k,xy in selected],indices=[k for k,xy in selected])

def build():
    used,old,hashes,prior,idx=previous()
    counts=Counter()
    eligible=[]
    for item in source_rows():
        qid,name,cid=item[:3]
        k=qid[:2]
        counts[k+'-total']+=1
        if qid in used or cid in old or cid in OMIT:
            counts[k+'-seen']+=1
            continue
        meta=idx.get(cid)
        if cid and (not meta or meta['generated_checker'] or not meta['executable'] or meta['input_mode']!='stdio' or meta['interaction_format']):
            counts[k+'-checker']+=1
            continue
        aliases={cid,meta['id'],*(meta['aliases'] or [])} if meta else set()
        if aliases & (old|OMIT):continue
        q=choose(*item)
        if isinstance(q,str):
            counts[k+'-'+q]+=1
            continue
        if not prior.add(q['body']):
            counts[k+'-near']+=1
            continue
        q['rating']=meta['rating'] if meta else None
        q['aliases']=sorted(aliases)
        old.update(aliases)
        counts[k+'-accepted']+=1
        eligible.append(q)
        if len(eligible)%100==0:print(qid,len(eligible),flush=True)
    print(counts)
    print(Counter((q['id'][:2], ('low' if q['rating']<=1800 else 'high') if q['rating'] else 'unknown') for q in eligible))
    jsonl(OUT/'pool.jsonl',eligible)
    save(OUT/'census.json',dict(counts=counts,history=hashes,seed=SELECTION_SEED,source=dm.REVISION,pool=sha(OUT/'pool.jsonl'),script=sha(Path(__file__))),freeze=True)

if __name__=='__main__':build()
