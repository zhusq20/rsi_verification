"""Exploratory sensitivity to the development panel. No access to acceptance pairs."""

from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from p1_summary import gains, read, write


def run(folder):
    plan = read(folder / "pilot.json")
    rng = np.random.default_rng(20261228)
    # Reuse the same random half across steps. Exclude the entire training batch.
    split = rng.random((5000, 24)).argsort(axis=1) < 12
    signs = []
    policies = []
    step_means = []
    rows = []
    for step in plan["steps"]:
        rec = read(folder / f"step-{step}.json")
        ids = rec["evaluation"]
        masks = split[:, [plan["dev"].index(q) for q in ids]]
        labels = [k for k in rec["runs"] if not k.startswith("repeat")]
        delta = np.array([[gains(rec, k)[q] for q in ids] for k in labels])
        assert labels[0] == "base" and (delta[0] == 0).all()
        x = (masks @ delta.T) / masks.sum(axis=1, keepdims=True)
        y = ((~masks) @ delta.T) / (~masks).sum(axis=1, keepdims=True)
        distinct = x[:, 1:] * y[:, 1:] > 0
        signs.append(distinct)
        for k, val in zip(labels[1:], distinct.mean(axis=0), strict=True):
            rows.append(dict(step=step, label=k, sign_agreement=val))
        groups = defaultdict(list)
        for o in rec["options"]:
            groups[o["qid"]].append(labels.index(o["label"]))
        per_group = []
        for indices in groups.values():
            # One half chooses after seeing the actual updates. Score on the other.
            def transfer(a, b):
                w = a == a.max(axis=1, keepdims=True)
                return (w * b).sum(axis=1) / w.sum(axis=1) - b.mean(axis=1)

            a, b = x[:, indices], y[:, indices]
            per_group.append((transfer(a, b) + transfer(b, a)) / 2)
        step_means.append(np.mean(per_group, axis=0))
        policies.extend(per_group)
    write(folder / "stability.csv", rows)
    print("same sign", np.concatenate(signs, axis=1).mean())
    print("choose on half, score on other, relative to random:")
    for k, z in [("groups", policies), ("steps", step_means)]:
        v = np.mean(z, axis=0)
        print(k, v.mean(), np.quantile(v, [0.025, 0.5, 0.975]), (v > 0).mean())
    print("per step", np.mean(step_means, axis=1))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
