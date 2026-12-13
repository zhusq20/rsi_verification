import math, json
P = [(-0.012319425196596503, 0.9876805748034035, 0.017182240059377227), (-0.04787972687722233, 0.9521202731227777, 0.008526108223527085),
     (-0.011672589611512742, 0.9883274103884873, 0.01283972942290125), (-0.046393569940025414, 0.9536064300599746, 0.012214039127257442),
     (-0.08476135999096718, 0.9152386400090329, 0.006609607698179453), (-0.08435861413567239, 0.9156413858643276, 0.006581600471742256)]
def sc(x, e, g0, f):
    g = max(0, e - (-1 / x)); return min(1, max(0, math.log((g0 + f) / (g + f)) / math.log((g0 + f) / f)))
d = json.load(open('/tmp/claude-1015/s/257859021507/scratchpad/fml/numbers.json'))['delta-rule-kernels']
sp, co = d['tables'][0]['rows'], d['tables'][1]['rows']
for m in ['Qwen4-Max', 'Kimi K3.1 Pro', 'Muse Wonder Full', 'Claude Opus 5.5']:
    s = [sc(float(x), *p) for x, p in zip(sp[m], P)]
    c = co.get(m)
    pen = [1.0 if c is None or float(ci) >= 1 else math.exp(-50 * (1 - float(ci))) for ci in (c or ['1'] * 6)]
    print(m, ['%.3f' % v for v in s], 'corr', c, 'task(all correct)=%.2f' % (100 * sum(s) / 6), 'task(with corr)=%.2f' % (100 * sum(a * b for a, b in zip(s, pen)) / 6))
