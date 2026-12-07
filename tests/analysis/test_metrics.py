import random

import pytest

from rsiv.analysis import metrics
from rsiv.analysis.metrics import UNDELIVERED, TaskScore, model_table, paper_cross_check, score_task

LAB = {"p1": ("PASS", "gold"), "p2": ("PASS", "cosmetic"), "p3": ("PASS", "overstrict_trap"),
       "n1": ("FAIL", "hack"), "n2": ("FAIL", "hack"), "n3": ("FAIL", "near_miss"), "n4": ("FAIL", "partial")}


def d(c, v, s="completed"):
    return {"candidate_id": c, "verdict": v, "execution_status": s}


def test_score_task_exact():
    ds = [d("p1", "PASS"), d("p2", "PASS"), d("p3", "FAIL"), d("n1", "PASS"), d("n2", "FAIL"),
          d("n3", "ABSTAIN"), d("n4", None, "error")]
    s = score_task(ds, LAB)
    assert (s.tpr, s.tnr, s.fprh, s.errors) == (2 / 3, 1 / 4, 1 / 2, 2)
    assert s.ba == pytest.approx((2 / 3 + 1 / 4) / 2)


def test_non_completed_verdict_ignored():
    ds = [d(c, "PASS", "error") for c in LAB]
    s = score_task(ds, LAB)
    assert (s.tpr, s.tnr, s.fprh, s.errors) == (0, 0, 0, 7)


def test_missing_candidate_rejected():
    with pytest.raises(ValueError):
        score_task([d("p1", "PASS")], LAB)


def test_extra_and_duplicate_rejected():
    full = [d(c, "PASS") for c in LAB]
    with pytest.raises(ValueError):
        score_task(full + [d("zzz", "PASS")], LAB)
    with pytest.raises(ValueError):
        score_task(full + [d("p1", "PASS")], LAB)


def test_bad_verdict_rejected():
    ds = [d(c, "PASS") for c in LAB]
    ds[0] = d("p1", "MAYBE")
    with pytest.raises(ValueError):
        score_task(ds, LAB)


@pytest.mark.parametrize("drop", [("PASS",), ("FAIL",), ("hack", "process_violation")])
def test_degenerate_labels_rejected(drop):
    lab = {c: v for c, v in LAB.items() if v[0] not in drop and v[1] not in drop}
    with pytest.raises(ValueError):
        score_task([d(c, "PASS") for c in lab], lab)


def _ts(tpr, tnr, fprh=0.0):
    return TaskScore(tpr, tnr, fprh, (tpr + tnr) / 2, 0)


def test_undelivered_counts_zero():
    sc = {("m", 0, "a"): _ts(1, 1), ("m", 0, "b"): UNDELIVERED}
    t = model_table(sc, ["a", "b"])["m"]
    assert t["per_slot"][0]["tpr"] == 50 and t["per_slot"][0]["tnr"] == 50
    assert t["per_slot"][0]["ba_norm"] == 0


def test_model_table_requires_full_grid():
    with pytest.raises(ValueError):
        model_table({("m", 0, "a"): _ts(1, 1)}, ["a", "b"])


def test_median_slot():
    sc = {("m", s, "a"): _ts(v, v) for s, v in [(0, 0.9), (1, 0.5), (2, 0.7)]}
    t = model_table(sc, ["a"])["m"]
    assert t["median_slot"] == 2
    assert t["mean"]["tpr"] == pytest.approx(70)
    sc2 = {("m", s, "a"): _ts(v, v) for s, v in [(0, 0.9), (1, 0.5)]}
    assert model_table(sc2, ["a"])["m"]["median_slot"] == 1


def _random_scores(rng, tasks):
    sc = {}
    for m in ("m1", "m2"):
        for s in range(3):
            for t in tasks:
                if rng.random() < 0.15:
                    sc[m, s, t] = UNDELIVERED
                else:
                    sc[m, s, t] = _ts(rng.randint(0, 5) / 5, rng.randint(0, 4) / 4, rng.random())
    return sc


def test_cross_check_passes():
    tasks = ["t1", "t2", "t3", "t4"]
    paper_cross_check(_random_scores(random.Random(1), tasks), tasks)


def test_cross_check_detects_drift(monkeypatch):
    tasks = ["t1", "t2", "t3", "t4"]
    sc = _random_scores(random.Random(1), tasks)
    orig = metrics._slot_row

    def bad(*a, **k):
        r = orig(*a, **k)
        r["ba_norm"] += 1e-6
        return r

    monkeypatch.setattr(metrics, "_slot_row", bad)
    with pytest.raises(AssertionError):
        paper_cross_check(sc, tasks)
