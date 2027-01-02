"""Inventory for the proposed P1 design. No model updates or probe logits."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "runs/full_rl/partial-02"
WINDOWS = (33, 193, 321)
TESTS = (0, 2, 3)


def rank(qid):
    return hashlib.sha256(("P1:" + qid).encode()).hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def all_pairs():
    ids = {q["id"] for q in json.loads((SOURCE / "train.json").read_bytes())}
    assert len(ids) == 383
    candidates = defaultdict(list)
    for start in range(0, len(ids), 4):
        for r in rows(SOURCE / f"base/answers-{start:03}.jsonl"):
            scores = r["scores"][:4]
            if r["id"] in ids and r["stopped"] and scores[1] == "P":
                if scores == "PPPP" or "W" in scores:
                    candidates[r["id"]].append(
                        (scores == "PPPP", r["length"], r["slot"])
                    )
    pairs = {}
    for qid, answers in candidates.items():
        choices = [
            (max(m, n) / min(m, n), i, j)
            for passed, m, i in answers
            if passed
            for other, n, j in answers
            if not other and 0.8 <= m / n <= 1.25
        ]
        if choices:
            _, i, j = min(choices)
            pairs[qid] = (i, j)
    return ids, pairs


def split():
    ids, pairs = all_pairs()
    chosen = sorted(pairs, key=rank)[:48]
    assert len(chosen) == 48
    folds = {q: i % 2 for i, q in enumerate(sorted(ids - set(chosen), key=rank))}
    return len(pairs), {q: pairs[q] for q in chosen}, folds


def signal(mask):
    # For a binary reward, all-zero and all-one masks both have zero advantage.
    return 0 if mask == 15 else mask


def inventory(probes, folds, start, size=32):
    counts = Counter()
    for step in range(start, start + size):
        batch = rows(SOURCE / f"A/batch-{step}.jsonl")
        assert len(batch) == 48 and len({r["id"] for r in batch}) == 12
        for j in range(0, 48, 4):
            group = batch[j : j + 4]
            qid = group[0]["id"]
            assert [(r["id"], r["slot"]) for r in group] == [(qid, k) for k in range(4)]
            if qid in probes:
                counts["probe"] += 1
                continue
            assert qid in folds
            masks = [
                sum((r["scores"][t] == "P") << k for k, r in enumerate(group))
                for t in range(4)
            ]
            first = masks[1]
            assert all(r["reward"] == ((first >> k) & 1) for k, r in enumerate(group))
            if not first:
                counts["zero"] += 1
                continue
            outcomes = [signal(first & masks[t]) for t in TESTS]
            counts["eligible"] += 1
            counts["informative"] += len(set(outcomes)) > 1
            counts["changed"] += sum(o != signal(first) for o in outcomes)
            counts["branches"] += len(set(outcomes) - {signal(first)})
    assert counts["eligible"] + counts["probe"] + counts["zero"] == 12 * size
    return counts


if __name__ == "__main__":
    available, probes, folds = split()
    print(
        "available pairs",
        available,
        "probes",
        len(probes),
        "folds",
        Counter(folds.values()),
    )
    print("pilot", inventory(probes, folds, 33, 4))
    total = Counter()
    for start in WINDOWS:
        summary = inventory(probes, folds, start)
        print(start, summary)
        total.update(summary)
    print("total", total)
