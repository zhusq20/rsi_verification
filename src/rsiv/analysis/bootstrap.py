"""Task-cluster bootstrap and the pre-registered decision rule of the primary endpoint (§5.6)."""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from rsiv.analysis.pairs import SEED, Counts

Stat = Callable[[dict[tuple[str, str], Counts]], float]


def bootstrap_draws(counts: dict[tuple[str, str], Counts], stat: Stat, n: int = 10000,
                    seed: int = SEED) -> np.ndarray:
    """`stat` on n resamples of the task ids, drawn with replacement; nan where `stat` is undefined.

    A task drawn m times contributes m copies of its counts (keyed by draw position).
    """
    tasks = sorted({t for t, _ in counts})
    if not tasks:
        return np.full(n, np.nan)
    per_task: dict[str, list] = {t: [] for t in tasks}
    for (t, rel), k in counts.items():
        per_task[t].append((rel, k))
    rows = [per_task[t] for t in tasks]
    picks = np.random.default_rng(seed).integers(0, len(tasks), size=(n, len(tasks)))
    out = np.empty(n)
    for b, pick in enumerate(picks):
        out[b] = stat({(pos, rel): k for pos, i in enumerate(pick) for rel, k in rows[i]})
    return out


def percentile_ci(point: float, draws: np.ndarray) -> tuple[float, float, float]:
    """(point, 2.5th, 97.5th percentile of the defined draws); nan bounds if none is defined."""
    ok = draws[~np.isnan(draws)]
    if not ok.size:
        return float(point), math.nan, math.nan
    lo, hi = np.percentile(ok, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def cluster_bootstrap(counts: dict[tuple[str, str], Counts], stat: Stat, n: int = 10000,
                      seed: int = SEED) -> tuple[float, float, float]:
    """(stat on the data, 95% percentile CI) from n task-cluster resamples; undefined resamples dropped."""
    return percentile_ci(stat(counts), bootstrap_draws(counts, stat, n, seed))


def decide(point: float, lo: float, hi: float, extra_fr_gap: float) -> str:
    """The pre-registered decision rule on Δ (§5.6).

    ValueError, with the reason, instead of a decision the rule cannot reach: Δ or a CI bound is
    undefined, or the gap is undefined where the rule needs it (lo > 0 and point >= 0.10).
    """
    if not all(math.isfinite(x) for x in (point, lo, hi)):
        raise ValueError("Δ or its 95% CI is undefined")
    if lo > 0 and point >= 0.10:
        if not math.isfinite(extra_fr_gap):
            raise ValueError("the extra_fr gap (R2 − R0) is undefined, so the FR-cost condition cannot be checked")
        return "valuable_with_fr_cost" if extra_fr_gap > 0.10 else "cross_family_valuable"
    if lo <= 0 <= hi:
        return "candidate_driven"
    return "inconclusive"
