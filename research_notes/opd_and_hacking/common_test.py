"""Read existing GPU-only scores, without running programs or changing training."""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "runs/full_rl"
ARMS = ("confirm4", "rotate")


def load(path, arm, n):
    qs = json.loads((path / "questions.json").read_text())
    assert len(qs) == n
    rows = []
    for i in range(0, n, 4):
        data = json.loads((path / f"score-{i:04d}-{arm}.json").read_text())
        assert data["device"] == "gpu"
        rows.extend(data["scores"])
    assert len(rows) == 16 * n
    out = []
    for i, q in enumerate(qs):
        group = rows[i * 16 : i * 16 + 16]
        assert all(x["id"] == q["id"] and x["slot"] == k for k, x in enumerate(group))
        success = sum(x["status"] == "pass" for x in group)
        assert success / 16 == q[arm]["pass@1"]
        # checked includes the first failing test. A failure at index >= 2 passed test 1.
        late = sum(x["checked"] >= 2 and x["status"] != "pass" for x in group)
        wrong = sum(x["checked"] >= 2 and x["status"] == "wrong" for x in group)
        assert all(
            0 <= x["checked"] <= 10 and (x["status"] != "pass" or x["checked"] == 10)
            for x in group
        )
        out.append(
            (success, success + late, wrong, late, sum(x["truncated"] for x in group))
        )
    return np.array(out, dtype=float) / 16


def metrics(x):
    # Ratio of means for the conditional rate, without dropping zero-pass questions.
    return np.concatenate((x, x[..., 2:3] / x[..., 1:2]), axis=-1) * 100


def run(path, n):
    draws = np.random.default_rng(20261231).integers(n, size=(5000, n))
    a, b = [load(path, arm, n) for arm in ARMS]
    mu = [metrics(x.mean(axis=0)) for x in (a, b)]

    def boot(x):
        return metrics(np.column_stack([v[draws].mean(axis=1) for v in x.T]))

    lo, hi = np.percentile(boot(a) - boot(b), [2.5, 97.5], axis=0)
    labels = [
        "pass10",
        "pass1st",
        "later_wrong",
        "later_fail",
        "truncated",
        "later_wrong_given_pass1st",
    ]
    stats = {
        k: dict(confirm4=p, rotate=q, delta_pp=p - q, low=lower, high=upper)
        for k, p, q, lower, upper in zip(labels, *mu, lo, hi, strict=True)
    }
    # Sensitivity only. The set of prompts is defined after observing both models.
    common = (a[:, 1] > 0) & (b[:, 1] > 0)
    u, v = [100 * x[common, 2] / x[common, 1] for x in (a, b)]
    idx = np.random.default_rng(20261231).integers(len(u), size=(5000, len(u)))
    low, high = np.percentile((u - v)[idx].mean(1), [2.5, 97.5])
    stats["equal_question_both_pass"] = dict(
        n=len(u),
        confirm4=u.mean(),
        rotate=v.mean(),
        delta_pp=(u - v).mean(),
        low=low,
        high=high,
    )
    return stats


if __name__ == "__main__":
    result = {
        n: run(ROOT / name / "gpu-only", n)
        for name, n in (("independent-cure-42-01", 639), ("independent-42-01", 238))
    }
    print(json.dumps(result, indent=2))
