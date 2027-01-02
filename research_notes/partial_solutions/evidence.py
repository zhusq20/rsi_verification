"""Offline eligibility and paired comparisons for partial programs. No training."""

import csv
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1] / "runs/full_rl/boundary-cf-v1/400"
P0 = HERE.parent / "boundary_p0"
ARMS = ("regular", "boundary")
SEEDS = (42, 137)


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def training():
    qs = table(EXP / "difficulty/questions.csv")
    cap = {q["id"]: int(q["pass8"]) for q in qs if q["pass8"]}
    assert len(cap) == 383

    def load(key):
        seed, arm, step = key
        path = EXP / f"speed/{seed}/{arm}/audit-{step}.json"
        rows = json.loads(path.read_bytes())["rows"]
        assert len(rows) == 48
        for j, (q, number, s) in enumerate(rows):
            assert number == seed * 1000000 + step * 128 + j and len(s) == (
                8 if q in cap else 4
            )
            assert q == rows[j // 4 * 4][0]
        return rows

    jobs = [(seed, a, step) for seed in SEEDS for a in ARMS for step in range(1, 401)]
    groups = defaultdict(list)
    with ThreadPoolExecutor(12) as pool:
        for (seed, a, step), rows in zip(jobs, pool.map(load, jobs), strict=True):
            for j in range(0, len(rows), 4):
                q = rows[j][0]
                if q in cap:
                    groups[q, seed, a].append([s for _, _, s in rows[j : j + 4]])
    assert len(groups) == 4 * 383 and all(len(v) == 12 for v in groups.values())
    results = []
    for (q, seed, arm), visits in groups.items():
        k = ARMS.index(arm)
        prior = False
        for visit, s in enumerate(visits, 1):
            f = sum(t == "P" * 8 for t in s)
            p = sum(t[k] == "P" and "W" in t[4:] for t in s)
            paid = sum(t[k] == "P" for t in s)
            active = 0 < paid < 4
            results.append(
                [q, seed, arm, cap[q], visit, f, p, paid, int(active), int(prior), *s]
            )
            prior = prior or f > 0
    with (HERE / "visits.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "id seed arm base16 visit full partial paid active prior_full s1 s2 s3 s4".split()
        )
        w.writerows(results)


def heldout():
    # model 0 = base, 1/2 and 3/4 = regular/minimum branches of each seed
    x = np.full((918, 5, 16), "", dtype="U8")
    for r in table(P0 / "source.csv"):
        n, m, i = map(int, (r["n"], r["model"], r["slot"]))
        assert not x[n, m, i] and len(r["scores"]) == 8
        x[n, m, i] = r["scores"]
    assert (x != "").all()
    return x


def terminal():
    qs = [q for q in table(EXP / "difficulty/questions.csv") if q["pass8"]]
    index = {q["id"]: j for j, q in enumerate(qs)}
    x = np.full((len(qs), 4, 4), "", dtype="U8")
    for m in range(4):
        root = EXP / f"speed/{SEEDS[m // 2]}/{ARMS[m % 2]}"
        for rank in range(2):
            for off in range(0, 200, 16):
                rows = json.loads((root / f"train-{rank}-{off}.json").read_bytes())[
                    "rows"
                ]
                for k, (q, _, s) in enumerate(rows):
                    if q not in index:
                        continue
                    assert len(s) == 8 and not x[index[q], m, k % 4]
                    x[index[q], m, k % 4] = s
    assert (x != "").all()
    return x, np.array([int(q["pass8"]) for q in qs])


def access4(f, p):
    # Random ordered sample without replacement: is a full program available
    # among four? Does a partial first answer have a full alternative?
    n = f.shape[-1]
    k = f.sum(-1)

    def miss(pool, draws):
        out = np.ones(k.shape)
        for i in range(draws):
            out *= np.maximum(0, pool - k - i) / (pool - i)
        return out

    return 1 - miss(n, 4), p.mean(-1) * (1 - miss(n - 1, 3))


def compare():
    x = heldout()
    z, c = terminal()
    metrics = []
    for label, ans, cap in [
        ("train", z, c),
        ("new", x[:, 1:], (x[:, 0] == "P" * 8).sum(1)),
    ]:
        t = ans.view("U1").reshape(*ans.shape, 8)
        w = (t[..., 4:] == "W").any(-1)
        f = ans == "P" * 8
        p = (t[..., 1] == "P") & w
        r = (t[..., 0] == "P") & w
        both = (t[..., :2] == "P").all(-1) & w
        available, rescue = access4(f, p)
        for stratum, mask in [
            ("any", cap > 0),
            ("none", cap == 0),
            ("4+", cap >= 4),
            ("all", cap >= 0),
        ]:
            n = mask.sum()
            boots = np.random.default_rng(2801).multinomial(n, np.ones(n) / n, 5000) / n
            for metric, y in [
                ("partial_min", p),
                ("pass4", available[..., None]),
                ("partial_then_full", rescue[..., None]),
                ("full", f),
                ("partial_reg", r),
                ("both_wrong", both),
                ("specific_min", p & ~r),
                ("partial_min_normal", p & ~(t == "R").any(-1) & ~(t == "T").any(-1)),
                ("audit4", (t[..., 4:] == "P").all(-1)),
                ("min_pass", t[..., 1] == "P"),
            ]:
                v = y[mask].mean(2) * 100
                d = v[:, 1::2] - v[:, ::2]
                vals = [
                    v[:, ::2].mean(),
                    v[:, 1::2].mean(),
                    *d.mean(0),
                    d.mean(),
                    *np.percentile(boots @ d.mean(1), [2.5, 97.5]),
                ]
                metrics.append(
                    [label, stratum, n, metric, *map(lambda x: round(x, 4), vals)]
                )
    with (HERE / "comparison.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "dataset base16 n metric regular_pct minimum_pct delta42 delta137 delta lo hi".split()
        )
        w.writerows(metrics)


def baseline():
    import hashlib

    data = EXP / "difficulty"
    qs = [q for q in table(data / "questions.csv") if q["pass8"]]
    pos = {q["id"]: j for j, q in enumerate(qs)}
    z = np.full((len(qs), 16), "", dtype="U5")

    def get(path):
        blob = path.read_bytes()
        extra = json.loads(path.with_suffix(".extra.json").read_bytes())
        assert hashlib.sha256(blob).hexdigest() == extra["base"]
        return [
            (json.loads(v), y)
            for v, y in zip(blob.splitlines(), extra["ok"], strict=True)
        ]

    with ThreadPoolExecutor(10) as pool:
        for rows in pool.map(
            get,
            [
                data / f"base-{rank}-{off}.jsonl"
                for rank in range(8)
                for off in range(0, 50, 8)
            ],
        ):
            for r, ok in rows:
                if r["id"] not in pos:
                    continue
                idx = (pos[r["id"]], r["slot"])
                assert not z[idx]
                z[idx] = "".join(s[0].upper() for s in r["statuses"]) + (
                    "P" if ok else "F"
                )
    assert (z != "").all()
    assert np.array_equal((z == "PPPPP").sum(1), [int(q["pass8"]) for q in qs])
    return z


def split_check():
    a = baseline()
    b, _ = terminal()
    x = heldout()
    out = []
    for label, base, ans in [("train", a, b), ("new", x[:, 0], x[:, 1:])]:

        def measures(y):
            t = y.view("U1").reshape(*y.shape, y.dtype.itemsize // 4)
            full = (t == "P").all(-1)
            minpass = t[..., 1] == "P"
            return {
                "full": full,
                "min_not_full": minpass & ~full,
                "min_wrong23": minpass & (t[..., 2:4] == "W").any(-1),
                "min_pass": minpass,
                "extra4_pass": (t[..., 4:] == "P").all(-1),
            }

        pre = measures(base)
        post = measures(ans)
        pre["pass4"] = np.repeat(
            access4(pre["full"][:, 8:], pre["min_not_full"][:, 8:])[0][:, None],
            16,
            axis=1,
        )
        post["pass4"] = access4(post["full"], post["min_not_full"])[0][..., None]
        cap = pre["full"][:, :8].sum(-1)
        for label2, mask in [
            ("any", cap > 0),
            ("none", cap == 0),
            ("both", (cap > 0) & pre["min_not_full"][:, :8].any(-1)),
            ("all", cap >= 0),
        ]:
            n = int(mask.sum())
            boots = np.random.default_rng(2801).multinomial(n, np.ones(n) / n, 5000) / n
            for metric in pre:
                before = pre[metric][mask, 8:].mean(1) * 100
                after = post[metric][mask].mean(2) * 100
                vals = [before.mean()]
                for k in range(2):
                    endpoints = after[:, k::2]
                    d = endpoints - before[:, None]
                    vals.extend(
                        [
                            endpoints.mean(),
                            *d.mean(0),
                            d.mean(),
                            *np.percentile(boots @ d.mean(1), [2.5, 97.5]),
                        ]
                    )
                out.append(
                    [label, label2, n, metric, *map(lambda x: round(x, 4), vals)]
                )
    with (HERE / "split.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["set", "base8", "n", "metric", "base_pct"]
            + [
                f"{a}_{v}"
                for a in ARMS
                for v in ["pct", "d42", "d137", "delta", "lo", "hi"]
            ]
        )
        w.writerows(out)


def opportunity():
    vs = table(HERE / "visits.csv")
    with (HERE / "opportunities.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "arm base16 groups mixed active_mixed tied_mixed positive_partial positive_partial_with_full positive_partial_with_prior_full".split()
        )
        for arm in ARMS:
            for label in ["all", "any", "none"]:
                rows = [
                    v
                    for v in vs
                    if v["arm"] == arm
                    and (label == "all" or (int(v["base16"]) > 0) == (label == "any"))
                ]
                full, p, active, prior = np.array(
                    [
                        [int(r[k]) for r in rows]
                        for k in ("full", "partial", "active", "prior_full")
                    ]
                )
                mixed = (full > 0) & (p > 0)
                w.writerow(
                    [
                        arm,
                        label,
                        len(rows),
                        mixed.sum(),
                        sum(active * mixed),
                        sum((1 - active) * mixed),
                        sum(p * active),
                        sum(p * active * mixed),
                        sum(p * active * prior),
                    ]
                )


def preview():
    # Only the first four tests are available to the proposed intervention.
    events = defaultdict(list)
    for v in table(HERE / "visits.csv"):
        if v["arm"] != "boundary":
            continue
        codes = [v[f"s{i}"][:4] for i in range(1, 5)]
        weak = [s[1] == "P" for s in codes]
        strong = [s == "PPPP" for s in codes]
        changed = weak != strong
        if not changed:
            continue
        name = "with_strong" if any(strong) else "no_strong"
        signal = "flat" if all(weak) else "active"
        for band in ["all", "any" if int(v["base16"]) else "none"]:
            events[band, name, signal].append(v["id"])
    with (HERE / "preview.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["base16", "group", "weak_signal", "groups", "unique_questions"])
        for k, v in sorted(events.items()):
            w.writerow([*k, len(v), len(set(v))])


if __name__ == "__main__":
    training()
    preview()
    opportunity()
    compare()
    split_check()
