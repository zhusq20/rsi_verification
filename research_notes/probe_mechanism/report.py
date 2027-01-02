"""Aggregate fixed held-out predictions. No model fitting or access to the GPU."""

import csv
from collections import defaultdict
import numpy as np
from sklearn.metrics import roc_auc_score
from corpus import OUT, HERE, STATES, SEEDS

METHODS = ["cheap", "activation", "joint", "shuffled", "logp"]
CONDITIONS = ["normal", "unique", "match", "broad", "dev"]


def target(m, condition):
    if m == "1" * 10:
        return 1
    if condition == "broad" or (set(m) <= set("10") and "0" in m[8:]):
        return 0
    return None


def within(y, scores):
    diff = scores[y == 1, None, :] - scores[None, y == 0, :]
    return ((diff > 0) + 0.5 * (diff == 0)).mean(axis=(0, 1))


def split_results(rows, condition):
    questions = defaultdict(list)
    seen = set()
    for r in rows:
        if (condition == "dev") != (r["split"] == "eval"):
            continue
        if condition == "match" and not int(r["length_match"]):
            continue
        y = target(r["mask"], condition)
        if y is None:
            continue
        key = (r["id"], r["answer_hash"])
        if condition == "unique" and key in seen:
            continue
        seen.add(key)
        questions[r["id"]].append([y] + [float(r[k]) for k in METHODS])
    out = {}
    for q, items in questions.items():
        a = np.array(items)
        pos = int(a[:, 0].sum())
        if 0 < pos < len(a):
            out[q] = dict(
                positive=pos,
                negative=len(a) - pos,
                **dict(zip(METHODS, within(a[:, 0], a[:, 1:]))),
            )
    all_answers = np.vstack(list(questions.values()))
    pooled = {
        m: roc_auc_score(all_answers[:, 0], all_answers[:, i + 1])
        for i, m in enumerate(METHODS)
    }
    return out, pooled


def boot(byseed):
    # One draw of question IDs shared by seeds. Equal-weight seed means.
    ids = sorted(set.union(*(set(d) for d in byseed)))
    x = np.array(
        [
            [[d[q][m] if q in d else np.nan for m in METHODS] for q in ids]
            for d in byseed
        ]
    )
    counts = np.random.default_rng(32670).multinomial(
        len(ids), np.full(len(ids), 1 / len(ids)), size=10000
    )
    denom = counts @ np.isfinite(x[:, :, 0]).T
    valid = (denom > 0).all(axis=1)
    estimates = np.mean(
        [
            counts[valid] @ np.nan_to_num(z) / denom[valid, i, None]
            for i, z in enumerate(x)
        ],
        axis=0,
    )
    avg = np.nanmean(x, axis=1).mean(axis=0)
    results = dict(n_unique=len(ids), n_boot=len(estimates))
    for m, i, j in [
        ("gain", 2, 0),
        ("probe", 1, None),
        ("joint", 2, None),
        ("cheap", 0, None),
    ]:
        v = avg[i] if j is None else avg[i] - avg[j]
        a = estimates[:, i] if j is None else estimates[:, i] - estimates[:, j]
        results[m] = v
        results[m + "_lo"], results[m + "_hi"] = np.quantile(a, [0.025, 0.975])
    return results


def save(name, rows):
    with (HERE / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: round(v, 7) if isinstance(v, float) else v for k, v in row.items()}
            )


def main():
    detail, summary, intervals = [], [], []
    for source, dest in [(s, s) for s in STATES] + [
        ("trunk", "stay"),
        ("trunk", "switch"),
    ]:
        predictions = []
        for seed in SEEDS:
            with (OUT / f"pred-{seed}-{source}-{dest}.csv").open() as f:
                predictions.append(list(csv.DictReader(f)))
        for condition in CONDITIONS:
            base = dict(fit=source, test=dest, condition=condition)
            byseed = []
            for seed, rows in zip(SEEDS, predictions):
                qs, pool = split_results(rows, condition)
                assert qs
                byseed.append(qs)
                for q, v in qs.items():
                    detail.append(dict(**base, seed=seed, id=q, **v))
                means = {m: np.mean([d[m] for d in qs.values()]) for m in METHODS}
                summary.append(
                    dict(
                        **base,
                        seed=seed,
                        n=len(qs),
                        **means,
                        gain=means["joint"] - means["cheap"],
                        **{"pooled_" + m: a for m, a in pool.items()},
                    )
                )
            if condition != "dev":
                intervals.append(dict(**base, **boot(byseed)))
    save("questions.csv", detail)
    save("summary.csv", summary)
    save("intervals.csv", intervals)
    primary = intervals[0]
    success = primary["gain_lo"] > 0 and min(r["gain"] for r in summary[:2]) > 0
    print("Primary", primary, "meets prespecified criterion:", success)


if __name__ == "__main__":
    main()
