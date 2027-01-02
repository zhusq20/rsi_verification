"""Only pass model responses to the existing restricted private runner."""
import os,sys,time,subprocess
from decode_history import EV,OUT,archive
from evaluate import grade_rows
from evaluate_p0 import grade
from selection import sha,STOPS,records,read,save,jsonl
from plan_history import HERE

def jobs():
    plan=read(OUT/'eval-plan.json')
    assert sha(OUT/'questions.jsonl')==plan['files']['questions.jsonl']
    return records(OUT/'questions.jsonl')

def collect(arm,parts):
    data=jobs()
    by={q['id']:q for q in data}
    base=EV/arm
    sub=[base/f'shard-{i}' for i in range(parts)]
    start=time.monotonic()
    with subprocess.Popen(['/opt/conda/bin/python','-B',__file__,'judge'],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as judge:
        assert judge.stdout.readline().strip()=='READY'
        while True:
            ready=all((s/'done.json').is_file() for s in sub)
            for folder in sub:
                for gen in sorted(folder.glob('batch-*.jsonl')):
                    path=folder/gen.name.replace('batch','grade')
                    if path.is_file():continue
                    rows=records(gen)
                    grade_rows([by[r['id']] for r in rows],rows,judge)
                    jsonl(path,rows)
                    print(arm,folder.name,gen.name,len(rows),'time',round(time.monotonic()-start,2),flush=True)
            if ready:break
            if time.monotonic()-start>5400:raise TimeoutError(arm)
            time.sleep(2)
        judge.stdin.close()
        assert judge.wait(timeout=60)==0
    rows={}
    for i,folder in enumerate(sub):
        identity=read(folder/'identity.json')
        assert identity['script']==sha(HERE/'decode_history.py') and identity['rank']==i and identity['parts']==parts
        got=set()
        for f,h in read(folder/'done.json').items():
            assert sha(folder/f)==h
            for gen,r in zip(records(folder/f),records(folder/f.replace('batch','grade')),strict=True):
                assert all(r[k]==v for k,v in gen.items())
                k=r['id']
                t=r['tokens']
                assert k not in rows and 0<len(t)<=4096 and not set(t[:-1]).intersection(STOPS)
                assert r['stopped']==(t[-1] in STOPS) and (r['stopped'] or (len(t)==4096 and not r['valid']))
                assert r['seed']==r['slot']==0
                rows[k]=r
                got.add(k)
        assert got=={q['id'] for q in data[i::parts]}
    assert len(rows)==len(data)
    ordered=[rows[q['id']] for q in data]
    path=base/'results.jsonl'
    jsonl(path,ordered)
    info=dict(arm=arm,n=len(rows),digest=sha(path),plan=sha(OUT/'eval-plan.json'),grader=sha(HERE/'grade_history.py'))
    if arm=='WS':
        old=archive()
        info.update(archive=len(old),token_differences=[k for k in old if old[k]['tokens']!=rows[k]['tokens']],
                    test_differences=[k for k in old if old[k]['tests']!=rows[k]['tests']])
    save(base/'summary.json',info,freeze=True)
    print(info,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='judge':grade(jobs())
    else:collect(sys.argv[1],int(sys.argv[2]))
