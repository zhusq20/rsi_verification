"""Out-of-question linear probes and fixed-output controls. No audit labels in fit."""

from collections import Counter, defaultdict
import csv
import json
import numpy as np
from scipy.linalg import solve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize, StandardScaler
from corpus import HERE, OUT, STATES, SEEDS, digest, load, questions, signature


def question_folds():
    return {
        q: i % 4
        for i, q in enumerate(
            sorted(
                [q for q, (s, _) in questions().items() if s == "train"],
                key=lambda q: digest(q.encode()),
            )
        )
    }


def label(mask):
    return 1 if mask[:8] == "1" * 8 else -1


def weights(ids):
    counts = Counter(ids)
    return np.array([1 / counts[q] for q in ids])


def group_indices(ids):
    out = defaultdict(list)
    for i, q in enumerate(ids):
        out[q].append(i)
    return out


class Features:
    def __init__(self, state, seed):
        rows = load(seed, state)
        with np.load(OUT / f"{state}-{seed}.npz") as f:
            assert f["signature"] == signature(rows) and f["plan"] == digest(
                (HERE / "PLAN_zh.md").read_bytes()
            )
            self.meta = {
                k: f[k].item() for k in f.files if k not in ("z", "lp", "lengths")
            }
            self.z = normalize(f["z"].astype(float))
            self.lp = f["lp"]
            self.lengths = f["lengths"]
        self.rows = rows
        self.ids = np.array([r["id"] for r in rows])
        folds = question_folds()
        self.fold = np.array([folds.get(q, -1) for q in self.ids])
        self.text = np.array([r["response"] for r in rows])
        self.y = np.array([label(r["mask"]) for r in rows])
        self.index = np.arange(len(rows))
        assert len(rows) == len(self.z) and np.isfinite(self.z).all()

    def controls(self):
        counts = Counter(zip(self.ids, self.text))
        sizes = Counter(self.ids)
        self.nums = np.array(
            [
                [
                    n,
                    len(s.splitlines()),
                    len(set(s.split())) / max(1, len(s.split())),
                    counts[q, s] / sizes[q],
                    p,
                ]
                for n, s, q, p in zip(self.lengths, self.text, self.ids, self.lp)
            ]
        )


def coefficients(k, y, w):
    # K + W^{-1} with an unpenalized intercept, solved via two RHS.
    a = solve(k + np.diag(1 / w), np.column_stack((y, np.ones(len(y)))), assume_a="pos")
    intercept = a[:, 0].sum() / a[:, 1].sum()
    return a[:, 0] - intercept * a[:, 1], intercept


def grams(X, Y):
    def matrix(m):
        return m.toarray() if hasattr(m, "toarray") else m

    return matrix(X @ X.T), matrix(Y @ X.T)


def fit(train, targets, seed):
    results = {name: defaultdict(dict) for name in targets}
    for fold in (0, 1, 2, 3, -1):
        keep = (train.fold >= 0) & (train.fold != fold)
        # Combine identical responses exactly, preserving original per-question weights.
        groups = group_indices(zip(train.ids[keep], train.text[keep], train.y[keep]))
        w_full = weights(train.ids[keep])
        x = train.index[keep][[ii[0] for ii in groups.values()]]
        w = np.array([w_full[ii].sum() for ii in groups.values()])
        y = train.y[x]
        assert np.isclose(w.sum(), len(set(train.ids[x])))
        parts = [(name, t, t.index[t.fold == fold]) for name, t in targets.items()]
        for _, t, ix in parts:
            assert set(t.ids[ix]).isdisjoint(train.ids[x])
        vec = TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"\S+", lowercase=False
        )
        vec.fit(train.text[keep])
        sc = StandardScaler().fit(train.nums[keep])

        def cat(key):
            return np.concatenate([getattr(t, key)[ix] for _, t, ix in parts])

        num = grams(
            normalize(sc.transform(train.nums[x])), normalize(sc.transform(cat("nums")))
        )
        txt = grams(vec.transform(train.text[x]), vec.transform(cat("text")))
        z = grams(train.z[x], cat("z"))
        cheap = tuple((a + b) / 2 for a, b in zip(num, txt))
        joint = tuple((a + b + c) / 3 for a, b, c in zip(num, txt, z))
        rng = np.random.default_rng(9142 + seed + fold)
        perm = []
        for _, t, ix in parts:
            order = np.arange(len(ix))
            for ii in group_indices(t.ids[ix]).values():
                order[ii] = rng.permutation(ii)
            perm.extend(order + len(perm))
        for method, (kernel, cross) in [
            ("cheap", cheap),
            ("activation", z),
            ("joint", joint),
        ]:
            a, b = coefficients(kernel, y, w)
            pred = cross @ a + b
            if method == "joint":
                shuffled = pred + (z[1][perm] - z[1]) @ a / 3
            start = 0
            for name, t, ix in parts:
                for j in ix:
                    d = results[name][j]
                    d[method] = pred[start]
                    if method == "joint":
                        d["shuffled"] = shuffled[start]
                    start += 1
    return results


def run(seed, name):
    items = {}
    for key in [name, "stay", "switch"] if name == "trunk" else [name]:
        t = Features(key, seed)
        if key == "base_on_stay":
            stay = Features("stay", seed)
            assert stay.rows == t.rows
            t.lp = stay.lp
        t.controls()
        items[key] = t
    t = items[name]
    (OUT / f"metadata-{seed}-{name}.json").write_text(json.dumps(t.meta, indent=2))
    print("fit", name, seed, flush=True)
    targets = {name: t}
    if name == "trunk":
        targets.update({k: items[k] for k in ("stay", "switch")})
    result = fit(t, targets, seed)
    for k, scores in result.items():
        target = targets[k]
        assert len(scores) == len(target.rows)
        with (OUT / f"pred-{seed}-{name}-{k}.csv").open("w") as f:
            writer = None
            for i, r in enumerate(target.rows):
                row = {a: r[a] for a in ("id", "slot", "split", "weak", "mask")}
                row.update(
                    length_match=int(
                        target.lengths[i] == r["length"] - int(r["stopped"])
                    ),
                    fold=target.fold[i],
                    answer_hash=digest(r["response"].encode()),
                    logp=target.lp[i],
                    **scores[i],
                )
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("states", nargs="*")
    args = p.parse_args()
    for name in args.states or STATES:
        assert name in STATES
        for seed in SEEDS:
            run(seed, name)
