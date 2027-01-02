"""Paired P2 sensitivity, keeping all 16 draws in the denominator."""

import csv
import json
import numpy as np
from replay import load, ROOT, HERE


def effects(seed):
    src = ROOT / str(seed)
    assignment = json.loads((src / "assignment.json").read_text())
    keys = ("original", "wrong", "wrong_complete", "strict")

    def scores(arm):
        by = {}
        for q, samples, _ in load(seed, arm):
            s = assignment["paid"][q]
            for m in samples:
                diff = int(m[s] == "1") - int(m[1 - s] == "1")
                by.setdefault(q, []).append(
                    [
                        diff * (m[8:] != "11"),
                        diff * ("0" in m[8:]),
                        diff * ("0" in m[8:] and set(m) <= set("01")),
                        m == "1" * 10,
                    ]
                )
        out = {q: np.mean(v, axis=0) for q, v in by.items()}
        ref = json.loads((src / "p2" / arm / "evaluation/by_question.json").read_text())
        assert all(
            y[0] == ref[q]["R"] and y[-1] == ref[q]["strict"] for q, y in out.items()
        )
        return out

    stay, switch = scores("stay"), scores("switch")
    group = set(assignment["switch"])
    assert len(group) == 256
    changed, same = [
        np.array([switch[k] - stay[k] for k in sorted(stay) if (k in group) == flag])
        for flag in (True, False)
    ]
    rng = np.random.default_rng(42200)
    samples = np.array(
        [
            changed[rng.integers(0, 256, 256)].mean(0)
            - same[rng.integers(0, 256, 256)].mean(0)
            for _ in range(5000)
        ]
    )
    lo, hi = np.quantile(samples * 100, [0.025, 0.975], 0)
    for name, a, b, lower, upper in zip(
        keys, changed.mean(0), same.mean(0), lo, hi, strict=True
    ):
        yield dict(
            seed=seed,
            measure=name,
            selected_pp=100 * a,
            others_pp=100 * b,
            did_pp=100 * (a - b),
            lo=lower,
            hi=upper,
        )


if __name__ == "__main__":
    with (HERE / "switch.csv").open("w", newline="") as f:
        data = [r for seed in (42, 137) for r in effects(seed)]
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
