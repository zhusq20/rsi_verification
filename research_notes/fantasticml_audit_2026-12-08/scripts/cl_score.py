import math, json
def sc(x,end,g0,f):
    g=max(0,end-x); return min(1,max(0,math.log((g0+f)/(g+f))/math.log((g0+f)/f)))
P={'ca':(1.0,1.4803267813267813,0.00889227892834609,1.5),'cb':(1.0,1.3239638932496076,0.011521891199736817,1.5),
   'a':(1.0,0.7060597324580161,0.02265479531348216,1),'b':(1.0,0.5094451385605907,0.032290657414461875,1),'c':(1.0,0.5327625078386116,0.01334119152668644,1)}
d=json.load(open('/tmp/claude-1015/s/257859021507/scratchpad/fml/numbers.json'))['circuit-localization']['tables']
site={'GPT-6.2 Astra':51.0,'Claude Fable 5.2':47.8,'Claude Opus 5.5':47.6,'Muse Wonder Full':36.7,'Gemini 4 Carbon':32.6,'Qwen4-Max':27.3,'EAP-IG + DAS':25.6,'EAP':25.3,'RelP':24.1,'DBM':22.8,'Kimi K3.1 Pro':21.6,'Full vector':19.3,'MAttr':11.3,'Random circuit':6.3}
f=lambda s: float(s.replace('†','')) if s else None
for m in d[0]['rows']:
    iia=[f(x) for x in d[0]['rows'][m]]
    cmd=[f(x) for x in (d[1]['rows'].get(m) or ['',''])]
    cpr=[f(x) for x in (d[2]['rows'].get(m) or ['',''])]
    s={}
    for k,(c,r) in zip(('ca','cb'),zip(cmd,cpr)):
        s[k]=None if c is None or r is None else sc(min(r,1.0)-c,*P[k][:3])
    for k,x in zip(('a','b','c'),iia): s[k]=sc(x,*P[k][:3])
    W=sum(v[3] for v in P.values())
    w0=sum((s[k] or 0)*P[k][3] for k in P)/W*100
    u0=sum((s[k] or 0) for k in P)/5*100
    print(f"{m:22s} site={site.get(m)} weighted(missing=0)={w0:.2f} unweighted(missing=0)={u0:.2f}", {k:(round(v*100,1) if v is not None else None) for k,v in s.items()})
