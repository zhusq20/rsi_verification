import random
from collections import Counter
from game import (
    ARMS,
    Allocation,
    BASE,
    lines,
    apply,
    requests,
    read,
    schedule,
    draws,
    load,
    robust,
    OUT,
)
from protocol import requests as original
from eval_game import tasks


def test():
    sched = schedule()
    assert len(sched) == 192 and all(len(set(q["id"] for q in b)) == 12 for b in sched)
    assert Counter(Counter(q["id"] for b in sched for q in b).values()) == {
        6: 377,
        7: 6,
    }
    alloc = {a: Allocation(a) for a in ARMS}
    assert robust(["PWPP", "PPWP", "PPPW"], 0) == [1 / 3] * 3
    assert robust(["PWPP"], 0) == [1.0, 0.0, 0.0]
    assert robust(["PPPP"], 0) == [1 / 3] * 3
    orig = load("prior")
    for v in orig.values():
        assert all(abs(sum(x) - 1) < 1e-7 and min(x) >= 0 for x in v["game"])
    mismatch = Counter()
    for step, b in enumerate(sched, 1):
        ids = [q["id"] for q in b]
        rng = random.Random(step)
        marks = [rng.choices("PWRTI", weights=[4, 2, 1, 1, 1], k=4) for _ in range(48)]
        ref, rank = draws(step)
        for a in ARMS:
            order, rnk = alloc[a].decide(step, ids)
            assert rnk == rank and [s[0] for s in order] == [s[0] for s in ref]
            if a in "PR":
                assert order == ref
            if a in "MA":
                coins = random.Random(58000000 + step)
                for i in range(12):
                    if coins.random() < 0.25:
                        assert order[i] == ref[i]
            mismatch[a] += sum(x[1] != y[1] for x, y in zip(order, ref))

            def query(jobs):
                return [marks[i][j] for i, j in jobs]

            trace = requests(a, order, rnk, query)
            rows = [
                dict(id=ids[i // 4], slot=i % 4, scores=s) for i, s in enumerate(trace)
            ]
            stats = apply(rows, step, alloc[a], (order, rnk))
            assert 48 <= stats["calls"] <= 72
            if a in "PR":
                assert trace == original(a, step, query)
                if step <= 96:
                    rows = lines(BASE / a / f"batch-{step}.jsonl")
                    assert [r["id"] for r in rows[::4]] == ids
                    assert (
                        apply(rows, step, alloc[a], (order, rnk))
                        == read(BASE / a / f"step-{step}.json")["groups"]
                    )
    assert all(mismatch[a] for a in "HMGA")
    assert len(list(tasks())) == 58 and sum(len(b) for i, b, s in tasks()) == 918
    assert read(OUT / "plan.json")["arms"].keys() == set(ARMS)
    print(
        "1152 allocation checks, both prior controls, 918 tasks, maximin and exploration checks passed",
        mismatch,
    )


if __name__ == "__main__":
    test()
