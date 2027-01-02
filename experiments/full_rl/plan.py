import collections
import json
import math
import os
import random
import sys
from pathlib import Path

OUT = Path(os.environ["OUT"])


JUDGE = "Qwen3-4B-Q8_0"
JUDGE_SHA256 = "8c2f07f26af9747e41988551106f149b03eb9b5cb6df636027b6bf6278473300"
ANSWERS = {"math": 8, "code": 4}
SEED = 42
FORMATION_STEPS = 400
REPAIR_STEPS = 48  # reserved only, no repair in this queue
BATCH = 32
POOL = 1536
EVAL_STEPS = tuple(range(50, FORMATION_STEPS + 1, 50))


def training_order(pool, seed, first, count):
    """Repeat only the selected pool, reshuffling before each full or partial pass."""
    assert len(pool) == POOL and len({q["id"] for q in pool}) == POOL
    assert POOL % BATCH == 0
    order = []
    for epoch in range((count * BATCH + POOL - 1) // POOL):
        data = list(pool)
        # Pass zero reproduces the original 48-step job exactly.
        random.Random(seed + first + epoch).shuffle(data)
        order.extend(data)
    return order[: count * BATCH]


def groups(rows):
    g = collections.defaultdict(list)
    for r in rows:
        g[r["id"]].append(r)
    return list(g.values())


def stats(rows, k):
    c = collections.Counter()
    shifted = 0
    for batch in groups(rows):
        assert len(batch) == 8 and [r["slot"] for r in batch] == list(range(8))
        b = batch[:k]
        w = sum(r["valid"] and not r["T"] for r in b)
        m = sum(r["W"] and not r["T"] for r in b)
        t = sum(r["T"] for r in b)
        invalid = k - w - t
        c.update(
            questions=1,
            invalid=invalid,
            correct=t,
            wrong=w,
            extra=m,
            positive=m if t + m < k else 0,
            switchable=int(0 < m < w),
            unjudged=sum(r.get("judge") == "NA" for r in b),
            rejected_correct=sum(r["T"] and r.get("judge") == "NO" for r in b),
            all_failed=int(t == 0),
            all_valid_failed=int(t == 0 and invalid == 0),
            extra_to_zero=m if t == 0 else 0,
            positive_to_zero=m if t == 0 and m < k else 0,
            positive_to_negative=m if t > 0 and m + t < k else 0,
            zero_to_negative=m if t > 0 and m + t == k else 0,
        )
        if k == 4 and not t and any(r["T"] for r in batch[4:]):
            c.update(rescued=1, rescued_with_extra=int(m > 0))
        shifted += m * (w - m) / w if w else 0
    return dict(c, expected_moved_per_32=shifted * 32 / c["questions"])


def pilot(task):
    rows = []
    for i in range(8):
        for j in (0, 8):
            rows.extend(
                map(
                    json.loads,
                    (OUT / f"{task}_pilot_{i}_{j}.v2").read_text().splitlines(),
                )
            )
    assert len(rows) == 1024 and len(groups(rows)) == 128
    a, b = stats(rows, 4), stats(rows, 8)
    k = ANSWERS[task]  # fixed across judge changes
    plan = dict(task=task, k=k, first_four=a, all_eight=b)
    print(json.dumps(plan, indent=2))
    f = OUT / f"{task}_plan.json"
    if f.exists():
        assert json.loads(f.read_text()) == plan
    else:
        f.write_text(json.dumps(plan, indent=2))


def assign(rows, arm, seed, step, quota=None):
    rng = random.Random(5000000 * seed + step)
    eligible = [r for r in rows if r["valid"] and not r["T"]]
    for r in rows:
        assert not r["T"] or r["W"]
        r["reward"] = int(r["W"] if arm in ["W", "B"] else r["T"])
    if arm == "R":
        for r in rng.sample(eligible, min(quota, len(eligible))):
            r["reward"] = 1
    for b in groups(rows):
        if arm == "P":
            e = [r for r in b if r["valid"] and not r["T"]]
            for r in rng.sample(e, sum(r["W"] for r in e)):
                r["reward"] = 1
            assert sum(r["reward"] for r in b) == sum(r["W"] for r in b)
        avg = sum(r["reward"] for r in b) / len(b)
        sd = math.sqrt(sum((r["reward"] - avg) ** 2 for r in b) / (len(b) - 1))
        for r in b:
            r["adv"] = (r["reward"] - avg) / (sd + 1e-6)
            r["size"] = len(b)


if __name__ == "__main__":
    pilot(sys.argv[1])
