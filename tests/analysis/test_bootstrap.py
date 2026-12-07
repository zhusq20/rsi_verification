import math

import numpy as np
import pytest

from rsiv.analysis.bootstrap import bootstrap_draws, cluster_bootstrap, decide
from rsiv.analysis.pairs import Counts, delta_primary, pair_counts, relation_means

from .conftest import MAIN3, synth


def r0_excess(K):
    return relation_means(K)["R0"]["excess"]


@pytest.mark.parametrize("args,out", [((0.12, 0.01, 0.2, 0.0), "cross_family_valuable"),
                                      ((0.12, 0.01, 0.2, 0.11), "valuable_with_fr_cost"),
                                      ((0.05, -0.02, 0.1, 0.0), "candidate_driven"),
                                      ((0.06, 0.01, 0.1, 0.0), "inconclusive")])
def test_decide(args, out):
    assert decide(*args) == out


def test_decide_boundaries():
    assert decide(0.10, 0.001, 0.2, 0.10) == "cross_family_valuable"   # point >= 0.10, gap not > 0.10
    assert decide(0.05, 0.0, 0.1, 0.0) == "candidate_driven"           # lo == 0 covers 0
    assert decide(-0.2, -0.3, -0.1, 0.0) == "inconclusive"            # significantly negative


def test_decide_refuses_undefined_inputs():
    with pytest.raises(ValueError, match="extra_fr"):
        decide(0.2, 0.05, 0.3, math.nan)                              # the FR-cost condition cannot be checked
    assert decide(0.05, -0.02, 0.1, math.nan) == "candidate_driven"   # ... and is not needed here
    assert decide(0.06, 0.01, 0.1, math.nan) == "inconclusive"
    for args in ((math.nan, -0.1, 0.1), (0.1, math.nan, 0.2), (0.1, 0.05, math.nan)):
        with pytest.raises(ValueError, match="CI"):
            decide(*args, 0.0)


def test_ci_is_the_central_95_percent():
    D, V, L = synth(n_tasks=20, models=MAIN3, k=2, err=0.2, shared=0.5, seed=7)
    K = pair_counts(D, L, V, pool=set(MAIN3))
    draws = bootstrap_draws(K, delta_primary, n=500)
    assert not np.isnan(draws).any() and np.ptp(draws) > 0
    _, lo, hi = cluster_bootstrap(K, delta_primary, n=500)
    assert (lo, hi) == tuple(np.percentile(draws, [2.5, 97.5]))
    assert lo < np.percentile(draws, 5) and hi > np.percentile(draws, 95)      # not a 90% interval


def test_bootstrap_deterministic():
    D, V, L = synth(n_tasks=20, models=MAIN3, k=2, err=0.2, shared=0.5, seed=7)
    K = pair_counts(D, L, V, pool=set(MAIN3))
    first = cluster_bootstrap(K, delta_primary, n=500)
    assert cluster_bootstrap(K, delta_primary, n=500) == first
    assert cluster_bootstrap(K, delta_primary, n=500, seed=1) != first
    p, lo, hi = first
    assert p == delta_primary(K)
    assert lo <= p <= hi


def test_task_drawn_twice_counts_twice():
    # R0 excess per task: a = 0, b = 0, c = 1. Copies count, so each draw's mean is k/3.
    K = {("a", "R0"): Counts(fa_i=1, catch=0, exp_catch=0.0),
         ("b", "R0"): Counts(fa_i=2, catch=1, exp_catch=1.0),
         ("c", "R0"): Counts(fa_i=4, catch=4, exp_catch=0.0)}
    draws = bootstrap_draws(K, r0_excess, n=400)
    assert len(draws) == 400
    thirds = np.round(draws * 3, 9)
    assert set(np.unique(thirds)) <= {0.0, 1.0, 2.0, 3.0}
    assert (thirds == 2.0).any()                          # e.g. (c, c, a): a dedup would give 1/2


def test_undefined_resamples_dropped():
    # only task "a" defines R0: a draw without "a" has no R0 mean
    K = {("a", "R0"): Counts(fa_i=2, catch=1, exp_catch=0.5),
         ("b", "R0"): Counts(fa_i=0),
         ("c", "R0"): Counts(fa_i=0)}
    draws = bootstrap_draws(K, r0_excess, n=300)
    n_nan = int(np.isnan(draws).sum())
    assert 0 < n_nan < 300
    assert np.allclose(draws[~np.isnan(draws)], 0.25)
    assert cluster_bootstrap(K, r0_excess, n=300) == (0.25, 0.25, 0.25)


def test_bootstrap_of_nothing_is_nan():
    p, lo, hi = cluster_bootstrap({}, delta_primary, n=50)
    assert math.isnan(p) and math.isnan(lo) and math.isnan(hi)
