"""Question-level endpoints. Only the single paid bit enters an update."""

import statistics
from collections import Counter


def advantage(status):
    assert len(status) == 128 and set(status) <= set("10ETI")
    adv = []
    groups = 0
    for pos in range(0, 128, 4):
        r = [int(s == "1") for s in status[pos : pos + 4]]
        groups += 0 < sum(r) < 4
        mean, sd = statistics.mean(r), statistics.stdev(r)
        adv.extend((x - mean) / (sd + 1e-6) for x in r)
    return adv, groups


def question(rows, masks, indices=None):
    c = Counter()
    for row, m in zip(rows, masks, strict=True):
        assert len(m) == 10 and set(m) <= set("10ETI")
        assert not (not row["stopped"] and m != "I" * 10)
        c.update(
            strict=m == "1" * 10,
            cut=not row["stopped"],
            invalid="I" in m,
            tokens=len(row["tokens"]),
        )
        wrong = "0" in m[8:]
        c["weak_wrong"] += m[:8].count("1") / 8 * wrong
        if indices is not None:
            i, j = indices
            assert 0 <= i < 8 and 0 <= j < 8 and i != j
            a, b = int(m[i] == "1"), int(m[j] == "1")
            c.update(
                R=(a - b) * wrong,
                R_fail=(a - b) * (m[8:] != "11"),
                A_wrong=a * wrong,
                B_wrong=b * wrong,
                A_pass=a,
                B_pass=b,
                all_normal_R=(a - b) * wrong * (set(m) <= set("01")),
            )
    return {k: v / len(rows) for k, v in c.items()}
