import json,sys,re
# usage: a34_ev.py task agent regex [fields] [kinds] [snip] [max]
task,agent,rx=sys.argv[1],sys.argv[2],re.compile(sys.argv[3],re.I|re.S)
fields=(sys.argv[4] if len(sys.argv)>4 else 'input,output').split(',')
kinds=sys.argv[5].split(',') if len(sys.argv)>5 and sys.argv[5] else None
snip=int(sys.argv[6]) if len(sys.argv)>6 else 200
mx=int(sys.argv[7]) if len(sys.argv)>7 else 60
n=0
with open('/tmp/claude-1015/s/257859021507/scratchpad/fml/events.jsonl') as f:
    for line in f:
        e=json.loads(line)
        if e.get('task')!=task or e.get('agent')!=agent: continue
        if kinds and e.get('kind') not in kinds: continue
        for fld in fields:
            s=e.get(fld)
            if not isinstance(s,str): s=json.dumps(s) if s is not None else ''
            m=rx.search(s)
            if m:
                a=max(0,m.start()-snip//3); 
                print(e['i'],e.get('role'),e.get('kind'),e.get('name'),fld,'|',s[a:a+snip].replace('\n','\\n'))
                n+=1
                break
        if n>=mx: break
