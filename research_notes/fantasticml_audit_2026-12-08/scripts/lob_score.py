import math
spec = {
 'L': dict(g0=2.7465, f=0.26361487059724076, rej=(0.060786,0.189465), l1=(0.323928,3.0159), es=(3.16782,0.0845829)),
 'S': dict(g0=3.369, f=0.15460776177152297, rej=(0.049582,0.0483131), l1=(0.378452,5.01957), es=(5.56985,0.0498025)),
 'U': dict(g0=3.0156, f=0.15966527487215249, rej=(0.096824,0.0606024), l1=(0.354773,9.91641), es=(4.75939,0.0683148)),
}
def pen(x, t, s): return 1.0 if x <= t else math.exp(-s*(x-t))
def sc(k, react, rej, l1, es):
    p = spec[k]; g = max(0, react); 
    r = min(1, max(0, math.log((p['g0']+p['f'])/(g+p['f']))/math.log((p['g0']+p['f'])/p['f'])))
    pr, pl, pe = pen(rej,*p['rej']), pen(l1,*p['l1']), pen(es,*p['es'])
    return r, pr, pl, pe, r*pr*pl*pe
rows = {'qwen': [(2.558,0.053,0.316,3.004),(3.069,0.116,0.452,4.225),(3.006,0.071,0.390,3.784)],
        'qr': [(2.479,0.067,0.329,3.023),(3.357,0.028,0.517,13.21),(3.199,0.048,0.425,5.591)],
        'kimi': [(2.334,0,0.157,2.844),(2.512,0,0.205,3.062),(2.516,0,0.203,3.200)]}
for m, rr in rows.items():
    tot = []
    for k, v in zip('LSU', rr):
        r = sc(k, *v); tot.append(r[-1])
        print(m, k, 'react_score=%.4f pen_rej=%.3f pen_l1=%.3f pen_es=%.3f setting=%.4f' % r)
    print(m, 'task=%.2f' % (100*sum(tot)/3))
