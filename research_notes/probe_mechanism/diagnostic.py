"""Post-hoc controls. Assign the same probe score to every weak passer in a question.
Then change the training loss to emphasize differences within questions."""

from collections import defaultdict
import csv
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import normalize
from corpus import OUT, SEEDS, STATES
from fit import Features, group_indices
from report import split_results, target, save


def centered_scores(t):
    # Each mixed question contributes the difference of class means, with
    # one target of +1 and the opposite difference paired with target -1.
    diff = []
    folds = []
    for ii in group_indices(t.ids).values():
        if t.fold[ii[0]] < 0 or len(set(t.y[ii])) < 2:
            continue
        x, y = t.z[ii], t.y[ii]
        diff.append(x[y == 1].mean(0) - x[y == -1].mean(0))
        folds.append(t.fold[ii[0]])
    folds = np.array(folds)
    diff = normalize(np.array(diff))
    scores = np.zeros(len(t.ids))
    for f in range(4):
        train = diff[folds != f]
        w = train.T @ np.linalg.solve(
            train @ train.T + np.eye(len(train)), np.ones(len(train))
        )
        scores[t.fold == f] = t.z[t.fold == f] @ w
    return scores, len(diff)


def diagnostic(name, seed):
    with (OUT / f"pred-{seed}-{name}-{name}.csv").open() as f:
        rows = list(csv.DictReader(f))
    t = Features(name, seed)
    diff, n = centered_scores(t)
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        assert (t.ids[i], t.rows[i]["slot"]) == (r["id"], int(r["slot"]))
        if r["split"] == "train":
            groups[r["id"]].append(float(r["activation"]))
        r["joint"] = diff[i]
    qs, _ = split_results(rows, "normal")
    keep = [
        r
        for r in rows
        if r["split"] == "train" and target(r["mask"], "normal") is not None
    ]
    y = np.array([target(r["mask"], "normal") for r in keep])
    s = np.array([float(r["activation"]) for r in keep])
    means = np.array([np.mean(groups[r["id"]]) for r in keep])
    return dict(
        state=name,
        seed=seed,
        questions=len(groups),
        mixed_y8=n,
        mixed_audit=len(qs),
        positive=int(y.sum()),
        negative=len(y) - int(y.sum()),
        pooled=roc_auc_score(y, s),
        pooled_question_mean=roc_auc_score(y, means),
        within=np.mean([r["activation"] for r in qs.values()]),
        within_centered_fit=np.mean([r["joint"] for r in qs.values()]),
    )


if __name__ == "__main__":
    records = [diagnostic(name, seed) for name in STATES for seed in SEEDS]
    save("diagnostic.csv", records)
