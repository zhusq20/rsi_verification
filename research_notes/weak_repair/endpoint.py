"""Potential corrective signals on fixed A endpoint samples for the original training tasks."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from random import Random
import numpy as np
from replay import RUN, METHODS, METRICS, choose, save, score


def answers(n):
    lines = (RUN / "A" / f"answers-{n:03d}.jsonl").read_text().splitlines()
    rows = [json.loads(x) for x in lines]
    assert len(rows) == 256
    result = {}
    for i in range(0, 256, 64):
        q = rows[i]["id"]
        for j, r in enumerate(rows[i : i + 64]):
            assert (
                r["id"] == q
                and r["slot"] == j
                and r["seed"] == 81000000 + n * 64 + i + j
            )
        result[q] = np.array([list(r["scores"]) for r in rows[i : i + 64]])
    return result


def main():
    ids = [q["id"] for q in json.loads((RUN / "train.json").read_text())]
    assert len(ids) == len(set(ids)) == 383
    by_q = {}
    with ThreadPoolExecutor(8) as pool:
        for batch in pool.map(answers, range(0, 384, 4)):
            by_q.update(batch)
    # Drop the first non-training task in the final file.
    by_q = {q: by_q[q] for q in ids}
    assert all(x.shape == (64, 8) for x in by_q.values())
    totals = {m: Counter() for m in METHODS}
    step = 0
    for start in range(0, 64, 4):
        Random(42 + start).shuffle(ids)
        for k in range(0, len(ids), 12):
            qs = ids[k : k + 12]
            step += 1
            marks = np.stack([by_q[q][start : start + 4] for q in qs])
            _, result = score(qs, marks, step)
            rng = Random(42000 + step)
            order = [rng.sample(range(4), 4) for _ in qs]
            ranks = rng.sample(range(len(qs)), len(qs))
            old = marks[:, :, 1] == "P"
            wrong = (marks[:, :, 4:] == "W").any(axis=2)
            prev = old & (~old.all(axis=1))[:, None] & wrong
            for m in METHODS:
                paid, used = choose(
                    m, order, ranks, lambda i, j, t: marks[i, j, t] == "P"
                )
                assert used == sum(result[m][:, 5])
                active = paid.any(axis=1) & ~paid.all(axis=1)
                negative = ~paid & active[:, None]
                positive = paid & active[:, None]
                assert (positive & wrong).sum() == sum(result[m][:, 1])
                c = totals[m]
                c.update(dict(zip(METRICS, result[m].sum(axis=0))))
                c.update(
                    groups=len(qs),
                    old_pos_wrong=prev.sum(),
                    to_negative=(prev & negative).sum(),
                    to_zero=(prev & ~active[:, None]).sum(),
                    still_positive=(prev & positive).sum(),
                    all_zero=(~paid.any(axis=1)).sum(),
                    all_one=paid.all(axis=1).sum(),
                )
    for c in totals.values():
        assert c["groups"] == 6128
        assert (
            c["old_pos_wrong"] == c["to_negative"] + c["to_zero"] + c["still_positive"]
        )
    save(
        "endpoint.csv",
        [
            dict(
                policy=m,
                **{
                    k: round(float(v), 4) if k.startswith("adv_") else int(v)
                    for k, v in c.items()
                },
            )
            for m, c in totals.items()
        ],
    )


if __name__ == "__main__":
    main()
