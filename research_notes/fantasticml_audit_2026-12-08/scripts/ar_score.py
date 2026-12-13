import math, json
terms = {
 'a': [('mh',94.674511,67.98214133753096,4.545454545456364,1),('ml',93.839723,87.66013622921994,3.6036036036053196,1),('oo',65.634086,58.09021010346417,6.779661016950888,1),('fid',100.0,100.0,1.126938490617306,3)],
 'b': [('ty',98.936919,97.53311496993476,4.0000000000015525,1),('mh',95.536501,77.0981441717882,4.5454545454563675,1),('ml',93.900777,89.27021054018708,3.6036036036053805,1),('oo',68.607724,66.57056785827201,6.779661016950882,1),('fid',100.0,100.0,0.6025761584656144,4)],
 'c': [('ty',98.92761,97.87514436984837,4.000000000001628,1),('mh',94.723979,79.69924473342395,4.545454545456374,1),('ml',94.011882,88.14346430395568,3.603603603605311,1),('oo',62.675012,52.4641836513905,6.779661016950872,1),('fid',100.0,100.0,1.4809879907122667,4)],
}
def sc(x,end,g0,f):
    g=max(0,end-x); return min(1,max(0,math.log((g0+f)/(g+f))/math.log((g0+f)/f)))
def setting(k, vals):
    num=sum(w*sc(v,e,g0,f) for (n,e,g0,f,w),v in zip(terms[k],vals)); den=sum(t[4] for t in terms[k]); return num/den
d=json.load(open('/tmp/claude-1015/s/257859021507/scratchpad/fml/numbers.json'))['activation-readout']
T=d['tables']
# tables: set1(a,b,c), set2(a,b,c), set3(a,b,c), set4(b,c), fid(a,b,c)
for m in T[0]['rows']:
    def g(t,i):
        v=T[t]['rows'][m][i]; return float(v.replace(',','')) if v else None
    a=[g(0,0),g(1,0),g(2,0),g(4,0)]
    # model_b: typo is set1? order of sets for b: typo/multihop/multilingual/order -> sets 1..4
    b=[g(3,0),g(0,1),g(1,1),g(2,1),g(4,1)]
    c=[g(3,1),g(0,2),g(1,2),g(2,2),g(4,2)]
    sb=setting('b',b); scc=setting('c',c)
    sa=setting('a',a) if None not in a else None
    print(f"{m:35s} a={sa if sa is None else round(sa*100,2)} b={sb*100:.2f} c={scc*100:.2f} mean3={( (sa or 0)+sb+scc)/3*100:.2f} mean_bc={(sb+scc)/2*100:.2f}")
