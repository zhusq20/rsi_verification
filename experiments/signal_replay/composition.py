"""Exact finite-archive accounting. Change group weights first, then the mix within groups."""

from collections import defaultdict
from statistics import mean

from diagnostics import RESULTS, table, write_csv


def decompose(rows, metric, group):
    strata = defaultdict(list)
    for r in rows:
        strata[r[group]].append(int(r[metric]))
    means = {k: mean(v) for k, v in strata.items()}
    uniform = mean(int(r[metric]) for r in rows)
    slots = sum(float(r["target_expected"]) for r in rows)
    assert abs(slots - 200) < 1e-7
    p = [float(r["target_expected"]) / slots for r in rows]
    between = sum(w * means[r[group]] for w, r in zip(p, rows, strict=True))
    actual = sum(w * int(r[metric]) for w, r in zip(p, rows, strict=True))
    within = sum(
        w * (int(r[metric]) - means[r[group]]) for w, r in zip(p, rows, strict=True)
    )
    assert abs(actual - between - within) < 1e-9
    return dict(
        outcome=metric,
        grouping=group,
        groups=len(means),
        uniform=uniform,
        resampled_group_means=between,
        priority=actual,
        between_pp=100 * (between - uniform),
        within_pp=100 * within,
        total_pp=100 * (actual - uniform),
    )


def main():
    rows = table(RESULTS / "fixed-A/prompt_weights.csv")
    assert len(rows) == 420
    dest = [
        decompose(rows, m, g)
        for m in ("strict", "hidden", "public")
        for g in ("id", "past_wins", "past_visits")
    ]
    write_csv(RESULTS / "fixed-A/composition.csv", dest)
    print(dest[0])


if __name__ == "__main__":
    main()
