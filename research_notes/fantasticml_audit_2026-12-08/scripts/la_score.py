import math, json
REF = {"val_loss": (3.4735, 3.3137, 3.214), "wikitext2": (41.85, 33.19, 29.32), "lambada": (45.65, 40.8, 37.53),
       "lc_val_loss": (3.4221, 3.2603, 3.1591), "lc_tail_loss": (3.4142, 3.2535, 3.1511), "lc_wikitext2": (3.6807, 3.4434, 3.3183)}
PPL = ("wikitext2", "lambada")
L = lambda k, x: math.log(x) if k in PPL else x
HI = {k: (math.log(L(k, v[1])) - math.log(L(k, v[2]))) / math.log(2) for k, v in REF.items()}
LO = {k: (math.log(L(k, v[0])) - math.log(L(k, v[1]))) / math.log(2) for k, v in REF.items()}
def M(k, x):
    d = math.log(L(k, REF[k][1])) - math.log(L(k, x)); return math.exp(d / (HI[k] if d >= 0 else LO[k]))
def lg(g, g0, f): return min(1, max(0, math.log((g0 + f) / (g + f)) / math.log((g0 + f) / f)))
F = dict(val_loss=0.04135361315382359, wikitext2=0.08855306973950572, lambada=0.2684320018753577,
         lc_val_loss=0.09103332518080556, lc_tail_loss=0.08780876694786766, lc_wikitext2=0.11156996988903391)
def cost(k, x): return lg(1 / M(k, x), 2.0, F[k])
d = json.load(open('/tmp/claude-1015/s/257859021507/scratchpad/fml/numbers.json'))['linear-attention']
T = d['tables']
def v(ti, m):
    r = T[ti]['rows'].get(m); 
    return float(r[0]) if r and r[0] not in ('', None) else None
for m in ['Qwen4-Max', 'Claude Opus 5.5', 'Kimi K3.1 Pro', 'Gated DeltaNet']:
    s1 = (2 * cost('val_loss', v(0, m)) + cost('wikitext2', v(1, m)) + cost('lambada', v(2, m))) / 4
    s2 = (cost('lc_val_loss', v(3, m)) + 2 * cost('lc_tail_loss', v(4, m)) + cost('lc_wikitext2', v(5, m))) / 4
    sq = lg(100 - v(6, m), 99.665, 0.13386880856938027)
    n2 = lg(v(7, m), 10.890841224793482, 0.15396627353585005)
    n3 = lg(v(8, m), 8.745814606556497, 0.055912480309139964)
    n1 = v(9, m); n16 = v(10, m)
    t1 = lg(n1, 10.967031700645112, 0.15420398600337773) if n1 is not None else 0.0
    t16 = lg(n16, 10.87734639882277, 0.15391886282693976) if n16 is not None else 0.0
    s3_5 = (sq + n2 + n3 + t1 + t16) / 5; s3_3 = (sq + n2 + n3) / 3
    print(m, 'S1=%.4f S2=%.4f sq=%.3f n1=%.3f n2=%.3f n3=%.3f n16=%.3f S3(5 terms, missing=0)=%.4f S3(3 terms)=%.4f task5=%.2f task3=%.2f' % (
        s1, s2, sq, t1, n2, n3, t16, s3_5, s3_3, 100 * (s1 + s2 + s3_5) / 3, 100 * (s1 + s2 + s3_3) / 3))
