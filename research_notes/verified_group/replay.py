"""Offline comparison on frozen training-question draws. No model calls."""

import csv
import json
import random
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from .policy import decide

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "runs/full_rl"
SEEDS = (42, 137)
TRIALS = 64
P2 = ("base", "p2/trunk", "p2/stay", "p2/switch")
HISTORIES = ("rotate", "confirm4", "sequential1", "sequential4")
DEV = tuple("dev/" + name for name in ("rotate", "confirm4", "matched", "sequential4"))
ARMS = (
    "rotate",
    "seq2",
    "confirm4",
    "screen4",
    "reuse4",
    "lazy4",
    "pair4",
    "group4",
    "group6",
    "confirm8",
    "reuse8",
    "lazy8",
    "pair8",
    "group8",
    "std8",
    "full4",
)


def read(path):
    return json.loads(path.read_bytes())


def groups(seed, source):
    """Do not double count the two A/B copies of the same starting history."""
    by_id = {}
    if source in P2:
        root = ROOT / "feedback-01" / str(seed) / source / "evaluation"
        reference = read(root / "by_question.json")
        for f in sorted(root.glob("train-*.jsonl")):
            for line in f.read_bytes().splitlines():
                row = json.loads(line)
                q = row["id"]
                seq = by_id.setdefault(q, [])
                assert reference[q]["split"] == "train" and row["slot"] == len(seq)
                seq.append((row["mask"], row["stopped"], row["length"]))
        count = 16
    elif source in DEV:
        root = ROOT / "hidden-confirm-zero-01" / str(seed) / source.split("/")[1]
        rates = read(root / "result.json")["dev"]["by_question"]
        reference = {q: {"strict": v} for q, v in rates.items()}
        for start in range(0, 93, 8):
            rows = read(root / f"dev-{start}.json")
            scores = read(root / f"strict-{start}.json")
            for row, mask in zip(rows, scores, strict=True):
                seq = by_id.setdefault(row["id"], [])
                assert row["slot"] == len(seq)
                seq.append((mask, row["stopped"], len(row["tokens"])))
        count = 16
    else:
        assert source in HISTORIES
        root = ROOT / "resistance-a-01" / str(seed) / (source + "_A")
        reference = read(root / "result.json")["panel"]["0"]
        for start in range(0, 512, 32):
            path = root / f"panel-0-{start}.json"
            raw = path.read_bytes()
            scores = read(root / ("score-" + path.name))
            assert sha256(raw).hexdigest() == scores["source"]
            for row, mask in zip(json.loads(raw), scores["masks"], strict=True):
                seq = by_id.setdefault(row["id"], [])
                assert row["slot"] == len(seq)
                seq.append((mask, row["stopped"], len(row["tokens"])))
        count = 4
    assert len(by_id) == (93 if source in DEV else 512)
    data = []
    for q, rows in sorted(by_id.items()):
        assert len(rows) == count
        assert sum(m == "1" * 10 for m, _, _ in rows) == reference[q]["strict"] * count
        assert all(
            len(m) == 10 and set(m) <= set("01IET") and (s or m == "I" * 10)
            for m, s, _ in rows
        )
        data.extend(rows[i : i + 4] for i in range(0, count, 4))
    return data


def draws(seed, count, questions):
    rng, extra = random.Random(42200 + seed), random.Random(2100 + seed)
    for _ in range(TRIALS):
        for offset in range(count // questions):
            epoch = list(range(offset, count, count // questions))
            rng.shuffle(epoch)
            for start in range(0, questions, 32):
                size = min(32, questions - start)
                order = [rng.sample(range(4), 4) for _ in range(size)]
                prefix = [rng.sample(range(8), 2) for _ in range(size)]
                priority = rng.sample(range(size), size)
                tests = [
                    t + extra.sample(sorted(set(range(8)) - set(t)), 6) for t in prefix
                ]
                yield epoch[start : start + 32], order, tests, priority


def grpo(y):
    z = y - y.mean(axis=-1, keepdims=True)
    return z / (y.std(axis=-1, ddof=1, keepdims=True) + 1e-6)


def metrics(
    weights, target4, target10, ref10, good, wrong, cut, lengths, calls, batches
):
    # Pool sums over batches and permutations before taking ratios.
    w = np.asarray(weights)
    pos = w > 0
    neg = w < 0
    active = pos.any(axis=-1)
    wp = np.maximum(w, 0)

    def dot(a, b):
        return (a * b).sum()

    norm = dot(w, w)

    def cosine(target):
        return dot(w, target) / np.sqrt(norm * dot(target, target)) if norm else 0

    def fit(target):
        return 1 - dot(w - target, w - target) / dot(target, target)

    def avg(x):
        return x.sum() / TRIALS

    return dict(
        calls_per_batch=calls / batches,
        active_tokens=avg(lengths * (w != 0)),
        cut_count=avg(cut),
        groups=avg(active),
        positives=avg(pos),
        negatives=avg(neg),
        pass10_pos=avg(pos & good),
        groups_with_pass10=avg((pos & good).any(axis=-1)),
        wrong_pos=avg(pos & wrong),
        wrong_per_pos=(pos & wrong).sum() / pos.sum(),
        wrong_per_draw=(pos & wrong).mean(),
        negative_cut=avg(neg & cut),
        positive_mass=avg(wp),
        wrong_mass=avg(wp * wrong),
        pass10_mass=avg(wp * good),
        cos_grpo10=cosine(ref10),
        cos_centered10=cosine(target10),
        fit_centered10=fit(target10),
        fit_centered4=fit(target4),
    )


def replay(job):
    source, seed = job
    data = groups(seed, source)
    count = len(data)
    masks = np.array([[list(m) for m, _, _ in row] for row in data])
    cut = np.array([[not s for _, s, _ in row] for row in data])
    lengths = np.array([[length for _, _, length in row] for row in data])
    matrix = masks == "1"
    good = matrix.all(axis=-1)
    wrong = (masks[:, :, 8:] == "0").any(axis=-1)
    order_ids = []
    results = {arm: [] for arm in ARMS}
    calls = dict.fromkeys(ARMS, 0)
    questions = 93 if source in DEV else 512
    batches = 0
    for ids, order, tests, priority in draws(seed, count, questions):
        batches += 1
        order_ids.extend(ids)

        # Selector receives only the query callback and permutations.
        def query(g, a, j):
            assert 0 <= j < 8
            return data[ids[g]][a][0][j] == "1"

        for arm in ARMS[:-1]:
            w, trail = decide(arm, query, order, tests, priority)
            assert len(trail) <= 4 * len(ids)
            results[arm].extend(w)
            calls[arm] += len(trail)
        # Over-budget reference, computed only after budgeted selection.
        y = matrix[
            np.array(ids)[:, None, None],
            np.arange(4)[None, :, None],
            np.array(tests)[:, None, :4],
        ].all(axis=-1)
        results["full4"].extend(2 * (y - y.mean(axis=-1, keepdims=True)))
        calls["full4"] += 16 * len(ids)
    ix = np.array(order_ids)
    g = good[ix]
    target10 = 2 * (g - g.mean(axis=-1, keepdims=True))
    ref10 = grpo(g)
    target4 = np.asarray(results["full4"])
    out = []
    for arm, w in results.items():
        out.append(
            dict(
                source=source,
                seed=seed,
                groups_in_panel=count,
                method=arm,
                **metrics(
                    w,
                    target4,
                    target10,
                    ref10,
                    g,
                    wrong[ix],
                    cut[ix],
                    lengths[ix],
                    calls[arm],
                    batches,
                ),
            )
        )
    return out


def main():
    jobs = [(source, seed) for source in (*DEV, *P2, *HISTORIES) for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = []
        for job, group in zip(jobs, pool.map(replay, jobs), strict=True):
            rows.extend(group)
            print(
                job,
                [(r["method"], round(r["cos_grpo10"], 3)) for r in group],
                flush=True,
            )
    with (HERE / "summary.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    k: round(float(v), 8) if isinstance(v, float) else v
                    for k, v in r.items()
                }
            )


if __name__ == "__main__":
    main()
