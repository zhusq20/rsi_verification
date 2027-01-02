"""Check the homogeneous error model using P2 training-question masks only."""

import csv
from math import comb, fsum
from pathlib import Path

if __package__:
    from .replay import pool
else:
    from replay import pool


def other_answers(counts, k):
    """Mean product of k distinct answers' single-test rates, via symmetric sums."""
    if len(counts) < k:
        raise ValueError("k distinct answers required")
    coefficients = [1] + [0] * k
    for n in counts:
        for i in range(k, 0, -1):
            coefficients[i] += coefficients[i - 1] * n
    return coefficients[k] / (comb(len(counts), k) * 8**k)


def same_answer(s, k):
    return comb(s, k) / comb(8, k)


def summarize(groups, k):
    all_counts = [s for counts in groups for s in counts]
    q = sum(all_counts) / (8 * len(all_counts))
    # The paired check uses the same questions in both columns. Each counts once.
    eligible = [counts for counts in groups if len(counts) >= k]
    return [
        k,
        len(all_counts),
        q,
        q**k,
        fsum(same_answer(s, k) for s in all_counts) / len(all_counts),
        len(eligible),
        fsum(fsum(same_answer(s, k) for s in xs) / len(xs) for xs in eligible)
        / len(eligible),
        fsum(other_answers(xs, k) for xs in eligible) / len(eligible),
    ]


def main():
    out = []
    for branch in ("base", "p2/trunk", "p2/stay", "p2/switch"):
        rows = {seed: pool(seed, branch) for seed in (42, 137)}
        for valid in (False, True):
            by_seed = {
                seed: [
                    [
                        m[:8].count("1")
                        for m in row
                        if "0" in m[8:] and (not valid or set(m) <= set("01"))
                    ]
                    for row in data
                ]
                for seed, data in rows.items()
            }
            for seed in (42, 137, "pooled"):
                groups = (
                    by_seed[seed] if seed != "pooled" else by_seed[42] + by_seed[137]
                )
                for k in (1, 2, 4, 8):
                    out.append([branch, seed, valid, *summarize(groups, k)])
    with Path(__file__).with_name("verification_check.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "checkpoint",
                "seed",
                "only_binary",
                "K",
                "N_audit_wrong",
                "pooled_q",
                "pooled_q_power_K",
                "observed_K",
                "eligible_question_seed_groups",
                "paired_same_answer",
                "paired_distinct_answers",
            ]
        )
        writer.writerows(out)


if __name__ == "__main__":
    main()
