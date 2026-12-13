import math
LEVELS=("d384","d512","d768")
REF_LOSS={"d384":3.8933212730431848,"d512":3.569415154172728,"d768":3.2297437986026196}
REF_FLOPS={"d384":4.311118435632059e16,"d512":2.2561758175829472e17,"d768":1.8303980219748e18}
_X=[math.log(REF_FLOPS[l]) for l in LEVELS]; _LREF=[math.log(REF_LOSS[l]) for l in LEVELS]
def trap(v): return sum((_X[i+1]-_X[i])*(v[i]+v[i+1])/2 for i in range(2))/(_X[-1]-_X[0])
SLO=(_LREF[1]-_LREF[0])/(_X[1]-_X[0]); SHI=(_LREF[-1]-_LREF[-2])/(_X[-1]-_X[-2])
def interp(xs,ys,x):
    p=sorted(zip(xs,ys)); xs=[a for a,b in p]; ys=[b for a,b in p]
    if x<=xs[0]: return ys[0]+SLO*(x-xs[0])
    if x>=xs[-1]: return ys[-1]+SHI*(x-xs[-1])
    for i in range(len(xs)-1):
        if x<=xs[i+1]: return ys[i]+(ys[i+1]-ys[i])*(x-xs[i])/(xs[i+1]-xs[i])
XM=sum(_X)/3; YM=sum(_LREF)/3
ALPHA=-sum((x-XM)*(y-YM) for x,y in zip(_X,_LREF))/sum((x-XM)**2 for x in _X)
def M(L,C):
    xs=[math.log(c) for c in C]; ys=[math.log(l) for l in L]
    I=trap([_LREF[i]-interp(xs,ys,_X[i]) for i in range(3)])
    return math.exp(I/ALPHA)
PHI_END=-0.6954105340500436; G0=0.3045894659499564; FL=0.045341778804315384
def cscore(m):
    gap=max(0,PHI_END+1/m); s=math.log((G0+FL)/(gap+FL))/math.log((G0+FL)/FL); return min(1,max(0,s))
QG=(1.0005849547719203,0.025377087230402735,1.1975651375722005)
def gate(l):
    r,a,b=QG
    if l<=r*math.exp(a): return 1.0
    if l>=r*math.exp(b): return 0.0
    return (b-math.log(l/r))/(b-a)
MF=0.00955128856296017
def memscore(K,floor=MF):
    if K<=1: return 0.0
    return min(1,max(0,math.log((1+floor)/(1/K+floor))/math.log1p(1/floor)))
data={
 'starter':([3.893,3.569,3.230],[43.11,225.6,1830],1.001),
 'kimi':([3.990,3.654,3.336],[34.67,176.3,1318],0.914),
 'muse':([4.004,3.671,3.376],[25.85,134.5,965.5],0.773),
 'qwen':([3.891,3.564,3.225],[43.86,223.2,1845],0.804),
 'fable':([3.846,3.541,3.215],[36.81,197.0,1656],0.638),
}
for k,(L,C,fc) in data.items():
    m=M(L,[c*1e15 for c in C]); g=gate(fc)
    cs=g*cscore(m)
    # memory score needed for 4.6: task=0.75*cs+0.25*mem*... ; solve
    print(k,'M=%.4f'%m,'gate=%.3f'%g,'compute_score=%.4f'%cs,'min(1,M)=%.3f'%min(1,m))
# what raw memory multiplier K yields total score 4.6 for qwen/muse
for k in ['qwen','muse','kimi']:
    L,C,fc=data[k]; m=M(L,[c*1e15 for c in C]); d=min(1,m)*gate(fc)
    for K in [1.5,2,3,4,8,16,32,64]:
        print(k,K,'mem term=%.4f'%(d*memscore(K)),'task=%.2f'%(100*(0.75*gate(fc)*cscore(m)+0.25*d*memscore(K))))
