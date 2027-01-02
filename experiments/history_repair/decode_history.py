"""Greedy evaluation with the project's full prefill and graph. Refill finished rows every 64 tokens."""
import os,sys,time
from plan_history import OUT,WS,HERE,ARMS
from selection import STOPS,sha,read,save,jsonl,records

EV=OUT/'evaluation'
def archive():
    source=WS/'original/S'
    assert read(source/'identity.json')['meta']==sha(WS/'S/model-400.json')
    rows={}
    for f,digest in read(source/'summary.json')['files'].items():
        assert sha(source/f)==digest
        for q in records(source/f): rows[q['id']]=q
    assert len(rows)==368
    return rows

def decode(arm,rank,parts):
    from rollout import Policy,prompt,torch
    from weights import restore
    assert os.environ.get('REPLAY_GPU_RUN') and torch.cuda.device_count()==1
    torch.cuda.set_device(0)
    assert arm in ('WS',*ARMS) and 0<=rank<parts
    source,a=(WS,'S') if arm=='WS' else (OUT,arm)
    meta=sha(source/a/'model-400.json')
    assert read(source/a/'verified-400.json')==dict(arm=a,step=400,meta=meta)
    if arm=='WS':assert meta==read(OUT/'plan.json')['reference']
    else:assert read(source/a/'complete.json')['plan_sha']==sha(OUT/'plan.json')
    assert sha(OUT/'prompts.jsonl')==read(OUT/'eval-plan.json')['files']['prompts.jsonl']
    folder=EV/arm/f'shard-{rank}'
    folder.mkdir(parents=True,exist_ok=True)
    save(folder/'identity.json',dict(arm=arm,meta=meta,rank=rank,parts=parts,plan=sha(OUT/'eval-plan.json'),
        script=sha(HERE/'decode_history.py'),batch=64,capacity=6144,limit=4096),freeze=True)
    qs=records(OUT/'prompts.jsonl')[rank::parts]
    assert all(set(q)=={'id','prompt','examples'} and not q['examples'] for q in qs)
    old=archive() if arm=='WS' else {}
    files=sorted(folder.glob('batch-*.jsonl'))
    done={r['id']:r for f in files for r in records(f)}
    queue=[q for q in qs if q['id'] not in done][::-1]
    assert len(queue)+len(done)==len(qs)
    clock=time.monotonic()
    print('start',arm,rank,len(queue),flush=True)
    pol=Policy(64,6144,full_prefill=True)
    pol.model.load_state_dict(restore(a,400,source=source),strict=True)
    assert set(STOPS)=={pol.tok.eos_token_id,pol.tok.pad_token_id}
    def flush(rows):
        f=folder/f'batch-{len(files):04d}.jsonl'
        jsonl(f,rows)
        files.append(f)
        done.update({r['id']:r for r in rows})
        audit=[k for k in done if k in old]
        delta=[k for k in audit if done[k]['tokens']!=old[k]['tokens']]
        print('done',len(done),'of',len(qs),'archive',len(audit),'diff',len(delta),'time',round(time.monotonic()-clock,1),flush=True)
    pending=[]
    active={}
    with torch.no_grad():
        chunk=torch.empty((64,64),device='cuda',dtype=torch.long)
        while queue or active:
            for slot in range(pol.b):
                if slot in active:continue
                if not queue:
                    pol.len[slot]=0
                    pol.ids[slot,0]=0
                    continue
                q=queue.pop()
                prefix=prompt(pol.tok,q)
                width=len(prefix)
                assert 0<width<=2048
                pre=torch.tensor([prefix],device='cuda')
                out=pol.model(input_ids=pre,logits_to_keep=1,use_cache=True)
                for layer,(key,val) in enumerate(out.past_key_values):
                    for j,src in enumerate([key,val]):
                        pol.cache[layer,j,slot:slot+1,:width].copy_(src.transpose(1,2))
                pol.ids[slot,0]=out.logits[0,-1].float().argmax()
                pol.len[slot]=width
                del out,pre
                active[slot]=(q['id'],[])
            for t in range(64):
                chunk[t]=pol.ids[:,0]
                pol.graph.replay()
                pol.ids[:,0]=pol.logits.argmax(-1)
                pol.len.add_(1)
            for slot,words in enumerate(chunk.T.contiguous().tolist()):
                if slot not in active:continue
                k,tokens=active[slot]
                for word in words:
                    tokens.append(word)
                    if word in STOPS:break
                stop=tokens[-1] in STOPS
                if stop or len(tokens)==4096:
                    pending.append(dict(id=k,tokens=tokens,slot=0,seed=0,stopped=stop,
                        response=pol.tok.decode(tokens,skip_special_tokens=True)))
                    del active[slot]
            if len(pending)>=24:
                flush(pending)
                pending=[]
    if pending:flush(pending)
    assert set(done)==set(q['id'] for q in qs)
    save(folder/'done.json',{f.name:sha(f) for f in files},freeze=True)
if __name__=='__main__':decode(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
