"""Do the old programs come back on the other display of their question?"""

from collections import Counter, defaultdict
import math
import numpy as np

from diagnostics import RESULTS, table, write_csv
from exposure_time import design
from freeze import HERE, OUT, load
from reuse_audit import compare, identity, LABELS, LOG, PROBE, prompt
from selection import key, records, read, save, sha

DESIGN = HERE / "protocol/OTHER_DISPLAY_zh.md"
DEST = RESULTS / "other-display"


def opposite(q):
    return q[0], 1 - q[1]


def greedy(bank):
    matches = {}
    for m in "ASRT":
        folder = OUT / "probe" / m
        meta = read(folder / "summary.json")
        for i in range(16):
            path = folder / f"part-{i}.jsonl"
            assert sha(path) == meta["files"][path.name]
            for row in records(path):
                k, v = row["id"].rsplit("-", 1)
                q = k, int(v)
                for direction, old in [("own", q), ("other", opposite(q))]:
                    if old in bank:
                        matches[m, old, direction] = compare(bank[old], row)
    entries = table(PROBE / "prompts.csv")
    out = []
    for r in entries:
        q = prompt(r)
        dual = opposite(q) in bank
        assert int(r["S_same_code"]) == matches["S", q, "own"][0]
        assert int(r["R_same_code"]) == matches["R", q, "own"][0]
        out.append(
            dict(
                id=q[0],
                show=q[1],
                selected=int(r["exposed"]),
                both_archived=int(dual),
                distinct=int(dual and bank[q][0] != bank[opposite(q)][0]),
                verified=int(r["verified"]),
                times=int(r["times"]),
                **{
                    f"{m}_{a}_{z}": matches[m, q, a][j]
                    for m in "ASRT"
                    for a in ("own", "other")
                    for j, z in enumerate(LABELS)
                },
            )
        )
    assert len(out) == 420 and sum(r["both_archived"] for r in out) == 388
    return out


def timing(bank):
    fixed = {prompt(r): r for r in table(PROBE / "prompts.csv")}
    records_by = {}
    for m, study in [("R", "RT"), ("S", "AS")]:
        batches = read(LOG / study / "selection.json")["batches"][m]
        for t in range(301, 401):
            p = OUT / m / f"batch-{t}.jsonl"
            assert sha(p) == batches[t - 301]
            v = defaultdict(list)
            for r in records(p):
                q = opposite(key(r))
                if q in bank:
                    v[q].append(compare(bank[q], r))
            for q, g in v.items():
                assert len(g) == 4
                records_by[t, q, m] = np.array(g).sum(axis=0)
    rows = []
    for t, q, m in sorted(records_by):
        if m != "R":
            continue
        log = fixed[q]
        steps = list(map(int, log["steps"].split()))
        rows.append(
            dict(
                id=q[0],
                show=q[1],
                step=t,
                times=len(steps),
                earlier=int(any(s < t for s in steps)),
                future=int(any(s >= t for s in steps)),
                distinct=int(
                    opposite(q) in bank and bank[q][0] != bank[opposite(q)][0]
                ),
                **{
                    f"{m}_{name}": int(records_by[t, q, m][j])
                    for m in "RS"
                    for j, name in enumerate(LABELS)
                },
            )
        )
    assert len(rows) == 1680 and all(
        q == 4 for q in Counter(prompt(r) for r in rows).values()
    )
    return rows


def allocation(x, chosen):
    """Exact subset sums for integer data between -2 and 2, conditioning on group size."""
    n = len(x)
    j = int(chosen.sum())
    observed = int(x @ chosen)
    distance = abs(n * observed - j * x.sum())
    nonzero = [int(v) for v in x if v]
    buckets = [Counter() for _ in range(len(nonzero) + 1)]
    buckets[0][0] = 1
    for i, v in enumerate(nonzero, 1):
        for k in range(min(j, i), 0, -1):
            buckets[k].update({s + v: w for s, w in buckets[k - 1].items()})
    tail = mass = 0
    for k in range(min(j, len(nonzero)) + 1):
        ways = math.comb(n - len(nonzero), j - k)
        for s, w in buckets[k].items():
            if abs(n * s - j * x.sum()) >= distance:
                tail += ways * w
            mass += ways * w
    assert mass == math.comb(n, j)
    return tail / mass


def signs(data):
    hist = Counter({0: 1})
    for x in data:
        old = hist
        hist = Counter({k + x: n for k, n in old.items()})
        hist.update({k - x: n for k, n in old.items()})
    return sum(w for s, w in hist.items() if abs(s) >= abs(sum(data))) / (
        2 ** len(data)
    )


def grouped_delta(rows):
    labels = [(j, d) for j in LABELS for d in ("own", "other", "specific")]
    values = []
    for r in rows:
        val = []
        for k in LABELS:
            a = r[f"R_own_{k}"] - r[f"S_own_{k}"]
            b = r[f"R_other_{k}"] - r[f"S_other_{k}"]
            val.extend([a, b, a - b])
        values.append(val)
    return labels, np.array(values)


def resampled(ids):
    n = len(ids)
    rng = np.random.default_rng(42200)
    for _ in range(40):
        samples = rng.integers(n, size=(500, n))
        yield np.bincount(
            (samples + np.arange(500)[:, None] * n).ravel(), minlength=500 * n
        ).reshape(500, n)


def cluster(group, rows):
    labels, x = grouped_delta(rows)
    ids = sorted({r["id"] for r in rows})
    n = len(ids)
    where = {k: i for i, k in enumerate(ids)}
    a = np.zeros((n, 2, len(labels)))
    cnt = np.zeros((n, 2))
    y = np.array([r["selected"] for r in rows])
    for i, r in enumerate(rows):
        pos = where[r["id"]], r["selected"]
        a[pos] += x[i]
        cnt[pos] += 1

    def diff(c):
        s = c @ cnt
        return 100 * (
            (c @ a[:, 1, :]) / s[:, 1, None] - (c @ a[:, 0, :]) / s[:, 0, None]
        )

    main = diff(np.ones((1, n)))[0]
    low, high = np.percentile(
        np.vstack([diff(c) for c in resampled(ids)]), [2.5, 97.5], axis=0
    )
    results = []
    for j, (metric, direction) in enumerate(labels):
        p = allocation(x[:, j], y)
        results.append(
            dict(
                group=group,
                label=metric,
                direction=direction,
                ids=n,
                records=len(rows),
                selected=int(y.sum()),
                selected_sum=int(x[:, j] @ y),
                other_sum=int(x[:, j] @ (1 - y)),
                diff=main[j],
                lo=low[j],
                hi=high[j],
                sharp_p=p,
            )
        )
    return results


def within(rows):
    pairs = defaultdict(list)
    for r in rows:
        if r["distinct"]:
            pairs[r["id"]].append(r)
    seq = []
    for k, g in pairs.items():
        assert len(g) == 2
        if g[0]["selected"] != g[1]["selected"]:
            seq.extend(sorted(g, key=lambda r: -r["selected"]))
    labels, x = grouped_delta(seq)
    delta = x[::2] - x[1::2]
    n = len(delta)
    assert n == 70
    lo, hi = np.percentile(
        np.vstack([100 * (c @ delta) / n for c in resampled(range(n))]),
        [2.5, 97.5],
        axis=0,
    )
    return [
        dict(
            label=k,
            direction=d,
            n=n,
            selected_sum=x[::2, j].sum(),
            other_sum=x[1::2, j].sum(),
            diff=100 * delta[:, j].mean(),
            lo=lo[j],
            hi=hi[j],
            sharp_p=signs(delta[:, j].tolist()),
        )
        for j, (k, d) in enumerate(labels)
    ]


def temporal(rows):
    out = []
    ids = sorted({r["id"] for r in rows})
    where = {k: i for i, k in enumerate(ids)}
    d = np.array([[r["R_" + k] - r["S_" + k] for k in LABELS] for r in rows]) / 4
    for mode in ("earlier", "future", "order"):
        p, y = design(rows, mode)
        w = np.zeros((len(ids), 1 + len(LABELS)))
        for i, r in enumerate(rows):
            a = w[where[r["id"]]]
            a[0] += p[i] * (1 - p[i])
            a[1:] += (y[i] - p[i]) * d[i]
        estimate = 100 * w[:, 1:].sum(axis=0) / w[:, 0].sum()
        low, high = np.percentile(
            np.vstack([100 * (c @ w[:, 1:]) / (c @ w[:, [0]]) for c in resampled(ids)]),
            [2.5, 97.5],
            axis=0,
        )
        for j, name in enumerate(LABELS):
            out.append(
                dict(
                    mode=mode,
                    records=len(rows),
                    tasks=len(ids),
                    label=name,
                    earlier=int(y.sum()),
                    diff=estimate[j],
                    lo=low[j],
                    hi=high[j],
                )
            )
    return out


def main():
    _, _, _, raw = load()
    bank = {q: identity(r) for q, r in raw.items()}
    prompts = greedy(bank)
    counts = []
    results = []
    for group, g in [
        ("all", prompts),
        ("distinct", [r for r in prompts if r["distinct"]]),
        ("verified", [r for r in prompts if r["verified"]]),
        ("failed", [r for r in prompts if not r["verified"]]),
    ]:
        results.extend(cluster(group, g))
        for e in [0, 1]:
            for arm in "ASRT":
                for z in LABELS:
                    ct = Counter(
                        (r[f"{arm}_own_{z}"], r[f"{arm}_other_{z}"])
                        for r in g
                        if r["selected"] == e
                    )
                    counts.append(
                        dict(
                            group=group,
                            selected=e,
                            arm=arm,
                            label=z,
                            n=sum(ct.values()),
                            own_only=ct[1, 0],
                            other_only=ct[0, 1],
                            both=ct[1, 1],
                            neither=ct[0, 0],
                        )
                    )
    paired = within(prompts)
    timed = timing(bank)
    frames = temporal(timed) + temporal([r for r in timed if r["distinct"]])
    suffix = {}
    for key_, rows in [
        ("prompts", prompts),
        ("summary", counts),
        ("contrasts", results),
        ("within", paired),
        ("visits", timed),
        ("timing", frames),
    ]:
        p = DEST / (key_ + ".csv")
        write_csv(p, rows, freeze=True)
        suffix[key_] = sha(p)
    save(DEST / "audit.json", dict(design=sha(DESIGN), files=suffix), freeze=True)
    for r in results + paired + frames:
        if r["label"] == "source":
            print(
                r.get("group", r.get("mode", "pairs")),
                r.get("direction", "cross"),
                r.get("records", r.get("n")),
                *(round(r[k], 3) for k in ("diff", "lo", "hi")),
                "%.5g" % r.get("sharp_p", float("nan")),
            )


if __name__ == "__main__":
    main()
