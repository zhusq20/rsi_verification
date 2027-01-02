from itertools import combinations
import numpy as np
from metrics import at_k, eligibility, partial, measure, paired, CONTRASTS
from local_control import assign_control, RULES
from design import OUT
import json


def test_metrics():
    for n in range(1, 8):
        for f in range(n + 1):
            for k in range(1, n + 1):
                assert np.isclose(
                    at_k(n, f, k),
                    np.mean(
                        [any(x < f for x in xs) for xs in combinations(range(n), k)]
                    ),
                )
    assert partial("WPPPWPPP") and partial("WPPPRWPP")
    assert not any(map(partial, ["WPPPTRPP", "WWPPWPPP", "WPWWPPPP", "IIIIIIII"]))
    ss = ["PPPPPPPP"] * 2 + ["WPPPWPPP", "WPPPTWPP"] + ["IIIIIIII"] * 28
    rows = [dict(scores=s, slot=i, length=7) for i, s in enumerate(ss)]
    assert eligibility(rows)["eligible"]
    m = measure(rows)
    assert (
        m["partial"] == m["full"] == 2 / 32
        and m["clean_partial"] == 1 / 32
        and m["invalid"] == 28 / 32
        and m["pass32"] == 1
    )
    # baseline = 1, D=3, C=5, B=7, A=9, independent effects 2 & 4
    data = np.tile(np.array([1, 9, 7, 5, 3]).reshape(1, 5, 1), (4, 1, 1))
    v = {row["contrast"]: row for row in paired(data, ["outcome"])}
    assert v["no_T"]["estimate"] == 2 and v["has_T"]["estimate"] == 4
    assert v["interaction"]["estimate"] == 0 and v["A-base"]["estimate"] == 8
    for name in CONTRASTS:
        assert v[name]["lo8"] == v[name]["hi8"] == v[name]["estimate"]
    for j in range(1, 33):
        raw = [
            json.loads(x)
            for x in (OUT / "A" / f"batch-{j}.jsonl").read_text().splitlines()
        ]
        n = {
            r: sum(bool(row["adv"]) for row in assign_control(raw, r, j)) for r in RULES
        }
        assert all(n[r] == n[r[1]] for r in RULES if len(r) == 2)
    print("verified at-k, metrics, factorial effects, bootstrap and matched groups")


if __name__ == "__main__":
    test_metrics()
