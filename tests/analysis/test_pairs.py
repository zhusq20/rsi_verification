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


def test_null_independent_errors_centre_on_zero():
    D, V, L = synth(n_tasks=30, models=MAIN3, k=3, err=0.2, shared=0.0, seed=10)
    null = permutation_null(D, L, V, pool=set(MAIN3), n=200)
    assert abs(null["null_mean"]["delta"]) < 0.03
    assert null["null_lo"]["delta"] <= null["observed"]["delta"] <= null["null_hi"]["delta"]


def test_null_detects_shared_errors():
    D, V, L = synth(n_tasks=30, models=MAIN3, k=3, err=0.2, shared=0.9, seed=4)
    null = permutation_null(D, L, V, pool=set(MAIN3), n=200)
    assert null["n"] == 200 and null["seed"] == 20261206
    assert null["method"] == "curveball"
    assert null["observed"]["R0"] < null["null_lo"]["R0"]
    assert null["observed"]["delta"] > null["null_hi"]["delta"]
    again = permutation_null(D, L, V, pool=set(MAIN3), n=200)
    assert repr(again) == repr(null)                     # deterministic; R1 is nan, and nan != nan


def test_null_main_and_second_pool_has_r1():
    models = [*MAIN3, "gpt-6.2-astra", "claude-opus-5-5", "gemini-3.8-flash-tiered"]
    D, V, L = synth(n_tasks=10, models=models, k=2, err=0.2, shared=0.0, seed=11)
    null = permutation_null(D, L, V, pool=set(models), n=50)
    m = relation_means(pair_counts(D, L, V, pool=set(models)))
    assert null["observed"]["R1"] == pytest.approx(m["R1"]["excess"])
    assert all(np.isfinite(null["null_mean"][r]) for r in ("R0", "R1", "R2"))


def _stratum_errors(D, L, verifiers, task_id):
    """Independently: per label stratum, each verifier's error count on the task (verifiers by id)."""
    vids = sorted(v["verifier_id"] for v in verifiers if v["task_id"] == task_id)
    out = {}
    for stratum in ("FAIL", "PASS"):
        out[stratum] = tuple(sum(d["verifier_id"] == vid and d["execution_status"] == "completed"
                                 and d["verdict"] in ("PASS", "FAIL") and d["verdict"] != stratum
                                 and L[d["candidate_id"]][0] == stratum for d in D) for vid in vids)
    return out


def test_null_keeps_verifier_and_candidate_error_counts_per_stratum(monkeypatch):
    from rsiv.analysis import pairs
    D, V, L = synth(n_tasks=3, models=MAIN3, k=2, err=0.3, shared=0.0, seed=5)
    D[0] = {**D[0], "verdict": "ABSTAIN"}                       # an ineligible cell
    D[40] = {**D[40], "verdict": "FAIL", "execution_status": "error"}
    seen = []
    orig = pairs._curveball

    def spy(err, eligible, n_rows, n, rng, burn_in, thin):
        out = orig(err, eligible, n_rows, n, rng, burn_in, thin)
        seen.append((err, eligible, n_rows, out))
        return out

    monkeypatch.setattr(pairs, "_curveball", spy)
    permutation_null(D, L, V, pool=set(MAIN3), n=30)
    [(err, eligible, n_rows, out)] = seen
    assert out.shape == (30, *err.shape) and len(err) == 6       # 3 tasks x 2 label strata
    assert (out.sum(axis=3) == err.sum(axis=2)).all()           # every verifier's errors per stratum
    assert (out.sum(axis=2) == err.sum(axis=1)).all()           # every candidate's errors
    assert (out[:, ~eligible] == err[~eligible]).all()          # ineligible cells never change
    assert not err[~eligible].any()
    assert (out != err).any(axis=(2, 3)).all()                  # every chain moves
    expected = sorted(tuple(c) for t in ("t000", "t001", "t002") for c in _stratum_errors(D, L, V, t).values())
    assert sorted(tuple(int(x) for x in row[:n]) for row, n in zip(err.sum(axis=2), n_rows)) == expected


def test_curveball_is_uniform():
    # 3x3, all row and column sums 1: the six permutation matrices are equally likely
    from rsiv.analysis.pairs import _curveball
    eye = np.eye(3, dtype=bool)[None]
    out = _curveball(eye, np.ones_like(eye), np.array([3]), 3000, np.random.default_rng(1), 15, 15)
    _, freq = np.unique(out.reshape(3000, 9), axis=0, return_counts=True)
    assert len(freq) == 6 and freq.min() > 400 and freq.max() < 600


def test_curveball_keeps_margins_and_ineligible_cells():
    from rsiv.analysis.pairs import _curveball
    rng = np.random.default_rng(2)
    eligible = rng.random((5, 7, 11)) < 0.85
    err = eligible & (rng.random((5, 7, 11)) < 0.4)
    n_rows = np.array([7, 7, 5, 3, 2])
    eligible[n_rows[:, None] <= np.arange(7)] = False             # padded rows
    err &= eligible
    out = _curveball(err, eligible, n_rows, 100, np.random.default_rng(3), 50, 5)
    assert (out.sum(axis=3) == err.sum(axis=2)).all() and (out.sum(axis=2) == err.sum(axis=1)).all()
    assert (out[:, ~eligible] == err[~eligible]).all()


def test_permutation_null_empty_pool_is_nan():
    null = permutation_null([], {}, [], pool=set(MAIN3), n=10)
    assert math.isnan(null["observed"]["delta"]) and math.isnan(null["null_mean"]["delta"])
    assert null["ineligible_cells"] == 0


def test_permutation_null_counts_ineligible_cells_and_states_the_caveat():
    # A on t: every candidate decided; B: one ABSTAIN (p2) and one execution error (n1); C on another task alone.
    c = vrow("gemini-4-hydrogen-high", "u", 0)
    decisions = (rows(A, A_VERDICTS)
                 + rows(B, {**B_VERDICTS, "p2": "ABSTAIN"})[:-3]
                 + [drow(B["verifier_id"], "t", "n1", None, "error")]
                 + rows(B, B_VERDICTS)[-2:]
                 + [drow(c["verifier_id"], "u", "n1", "PASS")])
    null = permutation_null(decisions, LAB, [A, B, c], pool=POOL | {c["model"]}, n=20)
    assert null["ineligible_cells"] == 2          # the lone verifier's task forms no chain
    assert "ineligible" in null["caveat"] and "conservative" in null["caveat"]


def test_permutation_null_test_size_runtime():
    D, V, L = synth(n_tasks=65, models=MAIN3, k=3, err=0.2, shared=0.3, seed=6, n_pass=8, n_fail=23)
    started = time.monotonic()
    null = permutation_null(D, L, V, pool=set(MAIN3), n=1000)
    assert time.monotonic() - started < 180
    assert np.isfinite(null["null_mean"]["delta"])
