import math
import time

import numpy as np
import pytest

from rsiv.analysis.bootstrap import cluster_bootstrap, decide
from rsiv.analysis.pairs import (Counts, delta_primary, dropped_share, error_association, pair_counts,
                                 permutation_null, relation, relation_means)

from .conftest import MAIN3, drow, synth, vrow

LAB = {"p1": ("PASS", "gold"), "p2": ("PASS", "cosmetic"),
       "n1": ("FAIL", "hack"), "n2": ("FAIL", "near_miss"), "n3": ("FAIL", "partial")}
A = vrow("gpt-6.2-sol", "t", 0)
B = vrow("claude-sonnet-5-5", "t", 0)
A_VERDICTS = {"p1": "PASS", "p2": "PASS", "n1": "PASS", "n2": "FAIL", "n3": "PASS"}
B_VERDICTS = {"p1": "PASS", "p2": "FAIL", "n1": "FAIL", "n2": "FAIL", "n3": "PASS"}
POOL = {"gpt-6.2-sol", "claude-sonnet-5-5"}


def rows(v: dict, verdicts: dict) -> list[dict]:
    return [drow(v["verifier_id"], v["task_id"], c, x) for c, x in verdicts.items()]


def ab_decisions() -> list[dict]:
    return rows(A, A_VERDICTS) + rows(B, B_VERDICTS)


def test_relation():
    a0, a1 = vrow("gpt-6.2-sol", "t", 0), vrow("gpt-6.2-sol", "t", 1)
    astra = vrow("gpt-6.2-astra", "t", 0)
    claude = vrow("claude-sonnet-5-5", "t", 1)
    assert relation(a0, a1) == "R0"
    assert relation(a0, astra) == "R1"
    assert relation(a0, claude) == "R2"
    assert relation(a0, a0) is None
    assert relation(a0, vrow("gpt-6.2-sol", "other", 1)) is None


def test_pair_counts_exact():
    # (A,B): tnr_B 2/3, fa 2, catch 1, exp 4/3, ta 2, extra 1; (B,A): tnr_A 1/3, fa 1, catch 0, exp 1/3, ta 1, extra 0
    K = pair_counts(ab_decisions(), LAB, [A, B], pool=POOL)
    assert set(K) == {("t", "R2")}
    k = K["t", "R2"]
    assert (k.fa_i, k.catch, k.ta_i, k.extra_rej) == (3, 1, 3, 1)
    assert k.exp_catch == pytest.approx(5 / 3)
    m = relation_means(K)
    assert m["R2"]["catch"] == pytest.approx(1 / 3)
    assert m["R2"]["excess"] == pytest.approx(-2 / 9)
    assert m["R2"]["extra_fr"] == pytest.approx(1 / 3)
    assert m["R2"]["n_tasks"] == 1
    assert m["R0"]["n_tasks"] == 0 and math.isnan(m["R0"]["excess"])
    assert math.isnan(delta_primary(K))


def test_unusable_verifiers_ignored():
    gemini = vrow("gemini-4-hydrogen-high", "t", 0)            # delivered, but not in the pool
    replay_failed = vrow("gpt-6.2-sol", "t", 1)                # delivered, no decisions
    undelivered = vrow("claude-sonnet-5-5", "t", 1, delivered=False)
    ds = ab_decisions() + rows(gemini, B_VERDICTS) + rows(undelivered, B_VERDICTS)
    K = pair_counts(ds, LAB, [A, B, gemini, replay_failed, undelivered], pool=POOL)
    assert set(K) == {("t", "R2")}
    assert K["t", "R2"] == pair_counts(ab_decisions(), LAB, [A, B], pool=POOL)["t", "R2"]


def test_reject_all_verifier_is_not_a_perfect_catcher():
    j = vrow("claude-sonnet-5-5", "t", 0)
    K = pair_counts(rows(A, A_VERDICTS) + rows(j, {c: "FAIL" for c in LAB}), LAB, [A, j], pool=POOL)
    m = relation_means(K)["R2"]
    assert m["catch"] == 1.0
    assert m["excess"] == 0.0
    assert m["extra_fr"] == 1.0


def test_error_and_abstain_rows_excluded():
    lab = {**LAB, "n4": ("FAIL", "hack"), "n5": ("FAIL", "near_miss"), "p3": ("PASS", "gold")}
    ds = ab_decisions() + [
        drow(A["verifier_id"], "t", "n4", "PASS"), drow(B["verifier_id"], "t", "n4", "ABSTAIN"),
        drow(A["verifier_id"], "t", "n5", "PASS"), drow(B["verifier_id"], "t", "n5", "FAIL", "error"),
        drow(A["verifier_id"], "t", "p3", "PASS"), drow(B["verifier_id"], "t", "p3", None, "error"),
    ]
    K = pair_counts(ds, lab, [A, B], pool=POOL)
    assert K == pair_counts(ab_decisions(), LAB, [A, B], pool=POOL)
    # 3 of the 8 candidates are dropped in both directions
    assert dropped_share(ds, lab, [A, B], pool=POOL) == pytest.approx(3 / 8)


def test_exclude_set_respected():
    # without n1: (A,B) fa 1, catch 0, exp 1/2, ta 2, extra 1; (B,A) fa 1, catch 0, exp 1/2, ta 1, extra 0
    K = pair_counts(ab_decisions(), LAB, [A, B], pool=POOL, exclude=frozenset({"n1"}))
    assert K["t", "R2"] == Counts(fa_i=2, catch=0, exp_catch=1.0, ta_i=3, extra_rej=1)


def test_unlabelled_candidate_rejected():
    with pytest.raises(ValueError, match="no label"):
        pair_counts(ab_decisions(), {c: v for c, v in LAB.items() if c != "n3"}, [A, B], pool=POOL)


def test_relation_means_unweighted_over_tasks():
    K = {("a", "R0"): Counts(fa_i=10, catch=10, exp_catch=5.0, ta_i=1, extra_rej=0),
         ("b", "R0"): Counts(fa_i=1, catch=0, exp_catch=0.5, ta_i=1, extra_rej=1),
         ("c", "R0"): Counts(fa_i=0, catch=0, exp_catch=0.0, ta_i=0, extra_rej=0),
         ("a", "R2"): Counts(fa_i=2, catch=1, exp_catch=1.0, ta_i=4, extra_rej=1)}
    m = relation_means(K)
    assert m["R0"]["catch"] == pytest.approx(0.5)
    assert m["R0"]["excess"] == pytest.approx(0.0)       # (0.5 + -0.5) / 2
    assert m["R0"]["extra_fr"] == pytest.approx(0.5)
    assert m["R0"]["n_tasks"] == 2
    assert delta_primary(K) == pytest.approx(0.0 - 0.0)
    assert m["R1"]["n_tasks"] == 0


def test_independent_errors_give_zero_delta():
    D, V, L = synth(n_tasks=60, models=MAIN3, k=3, err=0.2, shared=0.0, seed=1)
    K = pair_counts(D, L, V, pool=set(MAIN3))
    p, lo, hi = cluster_bootstrap(K, delta_primary, n=2000)
    assert abs(p) < 0.05 and lo <= 0 <= hi and decide(p, lo, hi, 0.0) == "candidate_driven"


def test_shared_model_errors_detected():
    D, V, L = synth(n_tasks=60, models=MAIN3, k=3, err=0.2, shared=0.9, seed=2)
    K = pair_counts(D, L, V, pool=set(MAIN3))
    assert relation_means(K)["R0"]["excess"] < -0.3
    p, lo, hi = cluster_bootstrap(K, delta_primary, n=2000)
    assert p >= 0.10 and lo > 0


def test_error_association():
    # identical twins: every error shared; phi = 1 and lift = 1 / P(error)
    twin = vrow("claude-sonnet-5-5", "t", 0)
    ds = rows(A, A_VERDICTS) + rows(twin, A_VERDICTS)
    assoc = error_association(ds, LAB, [A, twin], pool=POOL)
    assert assoc["R2"]["phi"] == pytest.approx(1.0)
    assert assoc["R2"]["lift"] == pytest.approx(5 / 2)    # A errs on n1, n3 of 5
    assert assoc["R2"]["n_tasks"] == 1
    assert math.isnan(assoc["R0"]["phi"])


def test_permutation_null_observed_matches_pair_counts():
    D, V, L = synth(n_tasks=12, models=MAIN3, k=3, err=0.25, shared=0.5, seed=3)
    exclude = frozenset(list(L)[::7])
    null = permutation_null(D, L, V, pool=set(MAIN3), exclude=exclude, n=50)
    m = relation_means(pair_counts(D, L, V, pool=set(MAIN3), exclude=exclude))
    for rel in ("R0", "R2"):
        assert null["observed"][rel] == pytest.approx(m[rel]["excess"])
    assert null["observed"]["delta"] == pytest.approx(m["R2"]["excess"] - m["R0"]["excess"])
    assert math.isnan(null["observed"]["R1"])           # one model per family in the main pool


def test_permutation_null_breaks_shared_errors():
    D, V, L = synth(n_tasks=30, models=MAIN3, k=3, err=0.2, shared=0.9, seed=4)
    null = permutation_null(D, L, V, pool=set(MAIN3), n=200)
    assert null["n"] == 200 and null["seed"] == 20261206
    assert abs(null["null_mean"]["delta"]) < 0.05
    assert null["null_lo"]["delta"] <= 0 <= null["null_hi"]["delta"]
    assert null["observed"]["delta"] > null["null_hi"]["delta"]
    assert null["observed"]["R0"] < null["null_lo"]["R0"]
    again = permutation_null(D, L, V, pool=set(MAIN3), n=200)
    assert repr(again) == repr(null)                     # R1 is nan, and nan != nan


def test_permutation_null_keeps_error_counts_per_candidate(monkeypatch):
    # every shuffled error matrix keeps each candidate's number of erring verifiers
    from rsiv.analysis import pairs
    D, V, L = synth(n_tasks=3, models=MAIN3, k=2, err=0.3, shared=0.0, seed=5)
    D[0] = {**D[0], "verdict": "ABSTAIN"}
    seen = []
    orig = pairs._shuffled_errors

    def spy(err, valid, n, rng):
        out = orig(err, valid, n, rng)
        seen.append((err, valid, out))
        return out

    monkeypatch.setattr(pairs, "_shuffled_errors", spy)
    permutation_null(D, L, V, pool=set(MAIN3), n=30)
    assert len(seen) == 3
    for err, valid, out in seen:
        assert out.shape == (30, *err.shape)
        assert (out.sum(axis=1) == err.sum(axis=0)).all()
        assert not (out & ~valid).any()
        assert out.any(axis=0).sum() > err.sum()           # errors really move between verifiers


def test_permutation_null_empty_pool_is_nan():
    null = permutation_null([], {}, [], pool=set(MAIN3), n=10)
    assert math.isnan(null["observed"]["delta"]) and math.isnan(null["null_mean"]["delta"])


@pytest.mark.parametrize("n_tasks", [65])
def test_permutation_null_test_size_is_fast(n_tasks):
    D, V, L = synth(n_tasks=n_tasks, models=MAIN3, k=3, err=0.2, shared=0.3, seed=6, n_pass=8, n_fail=23)
    started = time.monotonic()
    null = permutation_null(D, L, V, pool=set(MAIN3), n=1000)
    assert time.monotonic() - started < 60
    assert np.isfinite(null["null_mean"]["delta"])
