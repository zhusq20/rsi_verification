"""CPU trace replay, not a throughput measurement. No output feeds back into training."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ARMS = ("single", "eight")


def load(arm, n):
    from hidden_data import OUT

    ids = []
    rows = []
    for s in range(1, n + 1):
        batch = json.loads((OUT / arm / "audit" / f"step-{s}.json").read_text())["rows"]
        assert len(batch) == 128
        groups = [batch[j : j + 4] for j in range(0, 128, 4)]
        assert all(
            [r["slot"] for r in g] == list(range(4)) and len({r["id"] for r in g}) == 1
            for g in groups
        )
        ids.append([g[0]["id"] for g in groups])
        rows.append([r["length"] for r in batch])
    return np.array(ids), np.array(rows, dtype=int).reshape(n, 4, 8, 4)


def rounded(x, size=16):
    return (x + size - 1) // size * size


def advance(remaining, following, deadline, chunk, cap):
    # One device, 32 sequence slots. Gate the next four answers on four free slots.
    free = list(rounded(remaining).ravel())
    progress = np.zeros_like(following)
    for i, lens in enumerate(following):
        free.sort()
        start = rounded(free[3], chunk)
        if start >= deadline:
            break
        progress[i] = np.minimum(lens, min(cap, deadline - start))
        free[:4] = list(start + rounded(progress[i]))
    return progress


def summary(x, old, span, fixed=True):
    assert (old >= 0).all() and (old <= x).all()
    if fixed:
        assert (np.array(span) == rounded(x - old).max(axis=(1, 2, 3))).all()
    assert x.sum() <= 128 * sum(span)
    return dict(
        steps=len(span),
        rounds=int(sum(span)),
        mean_rounds=round(float(np.mean(span)), 1),
        old_tokens=float(old.sum() / x.sum()),
        old_answers=float((old > 0).mean()),
        entirely_old=float((old == x).mean()),
        mixed_answers=float(((old > 0) & (old < x)).mean()),
        fully_precomputed_steps=int(np.sum(np.array(span) == 0)),
    )


def replay(x, chunk=128, cap=0):
    assert cap % 16 == 0 and chunk % 16 == 0 and chunk > 0
    old = np.zeros_like(x)
    span = []
    for j, batch in enumerate(x):
        remaining = batch - old[j]
        d = rounded(remaining).max()
        span.append(d)
        if j + 1 == len(x) or not cap:
            continue
        for rank in range(4):
            old[j + 1, rank] = advance(remaining[rank], x[j + 1, rank], d, chunk, cap)
    assert not old[0].any()
    return summary(x, old, span)


def partial(x, chunk, extra, paired=None):
    # Compare a small amount of oversubscription to prefetch of a fixed batch.
    # Always consume pending groups on the following update, then prefer ready
    # groups in original queue order. Same 8 groups per card per update.
    # Each pass drains fully. All 4 siblings enter the same update.
    assert 0 <= extra <= 8 and chunk % 16 == 0
    n = len(x)
    seq = x.transpose(1, 0, 2, 3).reshape(4, -1, 4)
    # In paired mode both arms admit matching slots and release them only when both finish.
    scheduled = (
        seq
        if paired is None
        else np.maximum(seq, paired.transpose(1, 0, 2, 3).reshape(seq.shape))
    )
    pending = [[] for _ in range(4)]
    old = np.zeros_like(seq)
    used = np.full(seq.shape[:2], -1)
    spans = []
    for step in range(n):
        jobs = []
        bound = 0
        for rank in range(4):
            previous = pending[rank]
            assert len(previous) <= extra
            head = step * 8 + len(previous)
            stop = min((step + 1) * 8 + extra, n * 8, ((step // 16 + 1) * 16) * 8)
            cand = previous + list(range(head, stop))
            assert len(cand) >= 8 and all(used[rank, i] == -1 for i in cand)
            remaining = scheduled[rank, cand] - old[rank, cand]
            # Initially admit eight groups including any carryover.
            free = [0] * 32
            starts = []
            for group in remaining:
                free.sort()
                start = rounded(free[3], chunk)
                free[:4] = list(start + rounded(group))
                starts.append(start)
            starts = np.array(starts)
            finish = starts + rounded(remaining).max(axis=1)
            # The trainer is synchronous across ranks. Require all old groups
            # to finish and enough fresh groups for eight updates per rank.
            bound = max(
                bound, sorted(finish)[7], max(finish[: len(previous)], default=0)
            )
            jobs.append((cand, starts, finish))
        spans.append(bound)
        for rank, (cand, starts, finish) in enumerate(jobs):
            ready = [j for j, f in enumerate(finish) if f <= bound][:8]
            assert len(ready) == 8 and all(
                j in ready for j in range(len(pending[rank]))
            )
            pending[rank] = []
            for j, i in enumerate(cand):
                if j in ready:
                    used[rank, i] = step
                elif starts[j] < bound:
                    pending[rank].append(i)
                    old[rank, i] = np.minimum(scheduled[rank, i], bound - starts[j])
            assert pending[rank] == [] or len(pending[rank]) <= extra
    assert (used >= 0).all() and not any(pending)
    assert (np.abs(used - np.arange(n * 8)[None, :] // 8) <= 1).all()
    for rank in range(4):
        assert (np.bincount(used[rank], minlength=n) == 8).all()
    return summary(seq, np.minimum(seq, old), spans, False), used


def pack(ids, first_a, first_b, seed=42):
    """Group similar expected lengths, then shuffle full batches, avoiding a length curriculum."""
    scores = (first_a.max(axis=-1).ravel() + first_b.max(axis=-1).ravel()) / 2
    score = dict(zip(ids[:16].ravel(), scores, strict=True))
    assert len(score) == 512 and set(ids[16:32].ravel()) == set(score)
    ix = sorted(range(512), key=lambda i: -score[ids[16:32].ravel()[i]])
    rng = np.random.default_rng(seed)
    batches = np.array(ix).reshape(16, 32)
    # Round robin by rank before shuffling within each rank.
    batches = batches.reshape(16, 8, 4).transpose(0, 2, 1).copy()
    rng.shuffle(batches, axis=0)
    for batch in batches:
        for rank in batch:
            rng.shuffle(rank)
    assert sorted(batches.ravel()) == list(range(512))
    return batches.ravel()


def compare(data):
    out = []
    ids_a, x_a = data[ARMS[0]]
    ids_b, x_b = data[ARMS[1]]
    assert np.array_equal(ids_a, ids_b)
    for arm, (ids, x) in data.items():
        base = replay(x)

        def add(policy, z, baseline, **params):
            out.append(
                dict(
                    arm=arm,
                    policy=policy,
                    chunk=params.get("chunk", 0),
                    cap=params.get("cap", 0),
                    extra=params.get("extra", 0),
                    different_update_share=params.get("diff", 0.0),
                    **z,
                    reduction=1 - z["rounds"] / baseline["rounds"],
                )
            )

        add("sync", base, base)
        for chunk in [64, 128, 256]:
            for cap in [128, 512, 1024, 2048]:
                add("prefetch_one", replay(x, chunk, cap), base, chunk=chunk, cap=cap)
        for chunk in [64, 128, 256]:
            for extra in [1, 2, 4]:
                a, u = partial(x_a, chunk, extra)
                b, v = partial(x_b, chunk, extra)
                add(
                    "partial",
                    a if arm == ARMS[0] else b,
                    base,
                    chunk=chunk,
                    extra=extra,
                    diff=float((u != v).mean()),
                )
                if chunk == 128:
                    paired_result, used = partial(
                        x, chunk, extra, paired=x_b if arm == ARMS[0] else x_a
                    )
                    add("paired_partial", paired_result, base, chunk=chunk, extra=extra)
        if len(ids) >= 32:
            # Both arms use one frozen ordering based on the previous pass only.
            ix = pack(ids, x_a[:16], x_b[:16])
            y = x[16:32]
            b = replay(y)
            add("sync_second", b, b)
            for extra in [1, 2, 4]:
                a, u = partial(x_a[16:32], 128, extra)
                e, v = partial(x_b[16:32], 128, extra)
                add(
                    "partial_second",
                    a if arm == ARMS[0] else e,
                    b,
                    chunk=128,
                    extra=extra,
                    diff=float((u != v).mean()),
                )
                z, _ = partial(
                    y, 128, extra, paired=x_b[16:32] if arm == ARMS[0] else x_a[16:32]
                )
                add("paired_partial_second", z, b, chunk=128, extra=extra)

            add("sync_history_second", replay(y.reshape(-1, 4)[ix].reshape(y.shape)), b)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    if args.trace:
        with np.load(args.trace) as trace:
            assert 0 < args.n <= len(trace["ids"])
            results = compare(
                {a: (trace["ids"][: args.n], trace[a][: args.n]) for a in ARMS}
            )
    else:
        results = compare({a: load(a, args.n) for a in ARMS})
    with args.dest.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    for r in results:
        if r["chunk"] in [0, 128]:
            print(r)
