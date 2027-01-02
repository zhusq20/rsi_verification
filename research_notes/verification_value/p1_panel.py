"""Compare development panel sizes using only the four frozen P1 batches."""

from collections import defaultdict
from pathlib import Path
import sys
import numpy as np

from p1_summary import read, write, gains

PILOT = Path(__file__).resolve().parent / "p1_results"


def check(folder):
    plan = read(folder / "plan.json")
    pilot = read(PILOT / "pilot.json")
    assert plan["dev"][:24] == pilot["dev"] and len(set(plan["dev"])) == 157
    assert plan["steps"] == [33, 34, 35, 36] and plan["splits"] == 5000
    data = []
    checked = 0
    for step, ids in zip(plan["steps"], plan["batch_ids"], strict=True):
        rec = read(folder / f"step-{step}.json")
        old = read(PILOT / f"step-{step}.json")
        assert rec["options"] == old["options"] and rec["step"] == step
        assert list(rec["runs"]) == list(old["runs"])[:-2]
        assert rec["evaluation"] == [q for q in plan["dev"] if q not in ids]
        for label, r in rec["runs"].items():
            ref = old["runs"][label]
            assert r["stats"] == ref["stats"] and list(r["scores"]) == rec["evaluation"]
            for q in old["evaluation"]:
                assert r["scores"][q] == ref["scores"][q]
                checked += 1
        data.append(rec)
    assert checked == read(folder / "finished.json")["old_pairs_checked"]
    return plan, data


def scores(rec):
    labels = list(rec["runs"])
    assert labels[0] == "base"
    groups = defaultdict(list)
    for o in rec["options"]:
        groups[o["qid"]].append(labels.index(o["label"]))
    idx = np.array(list(groups.values()))
    assert idx.shape == (len(groups), 3)
    distinct = np.array([len(set(g)) > 1 for g in idx])
    deltas = [gains(rec, k) for k in labels]
    y = np.array([[r[q] for r in deltas] for q in rec["evaluation"]])
    assert (y[:, 0] == 0).all() and np.isfinite(y).all()
    return labels, idx, distinct, y


def evaluate(a, b):
    # Shape is splits x source groups x three possible tests. Uniform at ties.
    best = a == a.max(axis=-1, keepdims=True)
    chosen = (b * best).sum(axis=-1) / best.sum(axis=-1)
    return (chosen - b.mean(axis=-1)).mean(axis=-1)


def run_split(plan, records, mode, n, first, second, symmetric=True):
    assert not (first & second).any()
    agree = []
    same_best = []
    by_step = []
    baseline = []
    branches = []
    for rec in records:
        labels, idx, distinct, y = scores(rec)
        use = [plan["dev"].index(q) for q in rec["evaluation"]]

        def average(m):
            mask = m[:, use]
            assert mask.any(axis=1).all()
            return (mask @ y) / mask.sum(axis=1, keepdims=True)

        x, z = average(first), average(second)
        signs = x[:, 1:] * z[:, 1:] > 0
        agree.append(signs)
        for label, v in zip(labels[1:], signs.mean(axis=0), strict=True):
            branches.append(
                dict(mode=mode, n=n, step=rec["step"], label=label, agree=v)
            )
        a, b = x[:, idx], z[:, idx]
        # Equivalent tests share a label and therefore count as the same choice.
        same_best.append((a.argmax(axis=-1) == b.argmax(axis=-1))[:, distinct])
        baseline.append((a.mean() + b.mean()) / 2 if symmetric else b.mean())
        effect = evaluate(a, b)
        if symmetric:
            effect = (effect + evaluate(b, a)) / 2
        by_step.append(effect)
    agreement = np.column_stack(agree)
    best = np.column_stack(same_best)
    assert agreement.shape[1] == 24 and best.shape[1] == 16
    diff = np.mean(by_step, axis=0)
    lo, mid, hi = np.quantile(diff, [0.025, 0.5, 0.975])
    result = dict(
        mode=mode,
        n=n,
        sign=agreement.mean(),
        best=best.mean(),
        random_Y=np.mean(baseline),
        chosen_Y=np.mean(baseline) + diff.mean(),
        gain=diff.mean(),
        lo=lo,
        median=mid,
        hi=hi,
        win=(diff > 0).mean(),
        **{f"step{r['step']}": d.mean() for r, d in zip(records, by_step, strict=True)},
    )
    return result, branches


def simulate(plan, records):
    sizes = plan["sizes"]
    m = len(plan["dev"])
    trials = plan["splits"]
    rows = []
    by_label = []

    def add(*args):
        result, labels = run_split(plan, records, *args)
        rows.append(result)
        by_label.extend(labels)

    # Reproduce the historical split at n=24 and extend the same ordered pool.
    for n in sizes:
        rng = np.random.default_rng(plan["seed"])
        half = rng.random((trials, n)).argsort(axis=1) < n // 2
        add(
            "prefix",
            n,
            np.pad(half, ((0, 0), (0, m - n))),
            np.pad(~half, ((0, 0), (0, m - n))),
        )
    # Randomly pick nested panels, keeping the two sides disjoint as they grow.
    rng = np.random.default_rng(plan["seed"] + 1)
    order = rng.random((trials, m)).argsort(axis=1)
    for n in sizes:
        add("resampled", n, order < n // 2, order >= m - (n - n // 2))
    # Hold out the very same 45 questions for scoring; expand the selection side only.
    used = set().union(*plan["batch_ids"])
    clean = np.array([q not in used for q in plan["dev"]])
    k = clean.sum()
    assert k == 141
    perm = np.full_like(order, -1)
    perm[:, clean] = rng.random((trials, k)).argsort(axis=1)
    add("clean", k, (perm >= 0) & (perm < k // 2), perm >= k // 2)
    for n in [12, 24, 48, 96]:
        add("fixed_eval_45", n, (perm >= 0) & (perm < n), perm >= 96, False)
    # One independent-of-splitting, deterministic direction: old panel -> additions.
    pilot = np.arange(m)[None, :] < 24
    add("old_to_added", 24, pilot, ~pilot, False)
    return rows, by_label


def full_panel(plan, records):
    rows = []
    for n in plan["sizes"]:
        for rec in records:
            labels, idx, distinct, delta = scores(rec)
            ids = set(plan["dev"][:n])
            d = delta[[q in ids for q in rec["evaluation"]]]
            y = d.mean(axis=0)
            loo = (d.sum(axis=0) - d) / (len(d) - 1)
            for i, label in enumerate(labels[1:], 1):
                rows.append(
                    dict(
                        n=n,
                        step=rec["step"],
                        label=label,
                        actual=len(d),
                        Y=y[i],
                        stable=int((loo[:, i] * y[i] > 0).all()),
                    )
                )
    return rows


def fixed_questions(plan, records):
    # Keep the last 45 IDs fixed, including across repetitions. Bootstrap only
    # those IDs; each one carries every step, group, and action together.
    used = set().union(*plan["batch_ids"])
    clean = [q for q in plan["dev"] if q not in used]
    assert len(clean) == 141
    held = clean[96:]
    assert set(held).isdisjoint(plan["dev"][:24])
    rng = np.random.default_rng(plan["seed"] + 2)
    draws = rng.integers(len(held), size=(10000, len(held)))
    report = []
    detail = []
    for n in [12, 24, 48, 96]:
        train = clean[:n]
        per_step = []
        for rec in records:
            _, idx, _, delta = scores(rec)
            x = delta[[rec["evaluation"].index(q) for q in train]].mean(axis=0)[idx]
            z = delta[[rec["evaluation"].index(q) for q in held]][:, idx]
            per_step.append(evaluate(x[None, :, :], z))
        d = np.mean(per_step, axis=0)
        lo, hi = np.quantile(d[draws].mean(axis=1), [0.025, 0.975])
        report.append(dict(n=n, held=len(held), gain=d.mean(), lo=lo, hi=hi))
        detail.extend(dict(n=n, qid=q, gain=v) for q, v in zip(held, d, strict=True))
    return report, detail


def main(folder):
    plan, records = check(folder)
    results, branches = simulate(plan, records)
    assert abs(results[0]["sign"] - 0.38285) < 1e-12
    assert abs(results[0]["gain"] - (-0.0002212171567176208)) < 1e-12
    write(folder / "sizes.csv", results)
    write(folder / "agreement.csv", branches)
    fixed, detail = fixed_questions(plan, records)
    write(folder / "fixed.csv", fixed)
    write(folder / "fixed_questions.csv", detail)
    for row in fixed:
        print("fixed 45", row)
    full = full_panel(plan, records)
    write(folder / "full.csv", full)
    for r in results:
        print(
            r["mode"],
            r["n"],
            "sign, best, gain, split range, win, 4 steps:",
            *[
                round(r[k] * scale, 2)
                for k, scale in zip(
                    [
                        "sign",
                        "best",
                        "gain",
                        "lo",
                        "hi",
                        "win",
                        "step33",
                        "step34",
                        "step35",
                        "step36",
                    ],
                    [100, 100, 1e6, 1e6, 1e6, 100, 1e6, 1e6, 1e6, 1e6],
                    strict=True,
                )
            ],
        )
    for n in plan["sizes"]:
        v = [row for row in full if row["n"] == n]
        print(
            "full",
            n,
            "positive",
            sum(row["Y"] > 0 for row in v),
            "stable",
            sum(row["stable"] for row in v),
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
