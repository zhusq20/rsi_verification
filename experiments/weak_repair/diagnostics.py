"""Post hoc sensitivity checks for unfinished answers. No filtering of primary results."""

from report import OUT, ARMS, lines, tasks, write, N, check
import numpy as np


def per_question(arm):
    for n, qs, seed in tasks():
        rows = lines(OUT / arm / f"eval-{n:04d}.jsonl")
        check(rows, qs, seed)
        for j, q in enumerate(qs):
            gen = rows[N * j : N * (j + 1)]
            codes = [r["scores"] for r in gen]
            complete = np.array([r["stopped"] for r in gen], dtype=bool)
            assert all(s == "IIIIIIII" for r, s in zip(gen, codes) if not r["stopped"])
            partial = np.array([s[1] == "P" and "W" in s[4:] for s in codes])
            full = np.array([s == "PPPPPPPP" for s in codes])
            invalid = np.array(["I" in s for s in codes])
            assert not np.any(invalid & (partial | full))
            yield dict(
                arm=arm,
                id=q["id"],
                split="new" if n + j < 918 else "seen",
                partial=partial.mean(),
                old_pass=np.mean([s[1] == "P" for s in codes]),
                full=full.mean(),
                truncated=(~complete).mean(),
                invalid=invalid.mean(),
                remaining=(~(full | invalid | partial)).mean(),
                trunc_or_partial=(partial | ~complete).mean(),
                timeout_or_partial=np.mean(
                    [p or "T" in s for p, s in zip(partial, codes)]
                ),
            )


def main():
    arms = "S" + ARMS
    tab = {a: list(per_question(a)) for a in arms}
    for a in arms:
        assert [r["id"] for r in tab[a]] == [r["id"] for r in tab["S"]]
    keys = [
        "partial",
        "full",
        "truncated",
        "invalid",
        "remaining",
        "trunc_or_partial",
        "timeout_or_partial",
        "old_pass",
    ]
    rows = []
    diffs = []
    for split in ("new", "seen"):
        d = {
            a: np.array([[r[k] for k in keys] for r in tab[a] if r["split"] == split])
            for a in arms
        }
        n = len(d["S"])
        weights = (
            np.random.default_rng(421).multinomial(n, np.full(n, 1 / n), 10000) / n
        )
        for a, x in d.items():
            m = x.mean(axis=0)
            assert np.isclose(m[0] + m[1] + m[3] + m[4], 1)
            rows.append(
                dict(
                    arm=a,
                    split=split,
                    **dict(zip(keys, m)),
                    partial_among_old_pass=m[0] / m[-1],
                    partial_among_stopped=m[0] / (1 - m[2]),
                    full_among_stopped=m[1] / (1 - m[2]),
                )
            )
        for a, b in ("PR", "PS", "RS", "TS", "US", "TR", "PT"):
            for name, j in (
                ("partial_among_old_pass", -1),
                ("partial_among_stopped", 2),
            ):

                def ratio(arm):
                    denom = d[arm][:, j] if j == -1 else 1 - d[arm][:, j]
                    num = d[arm][:, 0]
                    return num.mean() / denom.mean(), (weights @ num) / (
                        weights @ denom
                    )

                va, ba = ratio(a)
                vb, bb = ratio(b)
                low, high = np.percentile((ba - bb) * 100, [2.5, 97.5])
                diffs.append(
                    dict(
                        split=split,
                        contrast=a + "-" + b,
                        metric=name,
                        estimate=(va - vb) * 100,
                        lo=low,
                        hi=high,
                    )
                )
            dx = (d[a] - d[b]) * 100
            ci = np.percentile(weights @ dx, [2.5, 97.5], axis=0)
            for k, est, (lo, hi) in zip(keys, dx.mean(axis=0), ci.T):
                diffs.append(
                    dict(
                        split=split,
                        contrast=a + "-" + b,
                        metric=k,
                        estimate=est,
                        lo=lo,
                        hi=hi,
                    )
                )
    write("failure-modes.csv", rows)
    write("failure-differences.csv", diffs)


if __name__ == "__main__":
    main()
