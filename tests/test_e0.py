"""Experiment 0: sentinel checkers with known verdicts gate the measurement apparatus."""
import fcntl
import json

import pytest

from rsiv import e0, paths
from rsiv.data.candidates import Candidate
from rsiv.data.vb_dataset import DatasetIntegrityError
from rsiv.replay import sentinels
from rsiv.replay.bridge import ReplayInfraError
from rsiv.store import RunStore

CHECK_NAMES = ["dataset_integrity", "counts", "replay_errors", "always_pass", "always_fail", "crash",
               "malformed", "gold_exact", "paper_cross_check"]


@pytest.mark.needs_data
@pytest.mark.needs_bwrap
def test_e0_passes_on_two_tasks(tmp_path, two_tasks, cands):
    run_dir = tmp_path / "e0"
    ids = [t.task_id for t in two_tasks]
    report = e0.run_e0(run_dir, ids)
    assert [c["name"] for c in report["checks"]] == CHECK_NAMES
    assert report["passed"] is True, [c for c in report["checks"] if not c["passed"]]
    assert json.loads((run_dir / "analysis/e0/e0_report.json").read_text()) == report

    store = RunStore(run_dir)
    rows = store.rows("verifiers")
    assert len(rows) == 10
    row = next(r for r in rows if r["verifier_id"] == f"sentinel-gold_exact__{ids[0]}__s0")
    final = store.bundle_dir(row["verifier_id"]) / "final"
    assert {k: v for k, v in row.items() if k != "checker_sha"} == {
        "verifier_id": f"sentinel-gold_exact__{ids[0]}__s0", "model": "sentinel-gold_exact", "family": "sentinel",
        "task_id": ids[0], "split": "e0", "slot": 0, "delivered": True, "failure_reason": None, "draws_used": 1,
        "repaired": False, "bundle_path": str(final), "attempt_id": "e0"}
    assert store.get_text(row["checker_sha"]) == (final / "checker.py").read_text()
    n_cands = sum(c.task_id in ids for c in cands)
    assert len(store.rows("decisions")) == 5 * n_cands

    gold = next(c for c in report["checks"] if c["name"] == "gold_exact")["detail"]
    assert isinstance(gold["fail_labelled_equal_to_gold"], int)
    assert "coercion" in gold["note"] and "noise" not in gold["note"]

    again = e0.run_e0(run_dir, ids)  # resumable: nothing is rebuilt or replayed twice
    assert again["passed"] is True
    assert len(store.rows("verifiers")) == 10 and len(store.rows("decisions")) == 5 * n_cands


@pytest.mark.needs_data
@pytest.mark.needs_bwrap
def test_e0_detects_broken_sentinel(tmp_path, two_tasks, monkeypatch):
    run_dir = tmp_path / "e0"
    ids = [two_tasks[0].task_id]
    monkeypatch.setitem(sentinels.SOURCES, "always_pass", sentinels.SOURCES["always_fail"])
    report = e0.run_e0(run_dir, ids)
    assert report["passed"] is False
    [failed] = [c for c in report["checks"] if not c["passed"]]
    assert failed["name"] == "always_pass"
    assert f"sentinel-always_pass__{ids[0]}__s0" in json.dumps(failed["detail"])

    # A run dir built with other sentinel sources is never silently resumed.
    monkeypatch.undo()
    with pytest.raises(ValueError, match="checker"):
        e0.run_e0(run_dir, ids)


@pytest.mark.needs_data
def test_unknown_task_ids_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(e0, "verify_dataset", lambda hf: None)
    with pytest.raises(ValueError, match="no-such-task"):
        e0.run_e0(tmp_path / "e0", ["no-such-task"])


def test_empty_task_list_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(e0, "verify_dataset", lambda hf: pytest.fail("must not start"))
    with pytest.raises(ValueError, match="no task ids"):
        e0.run_e0(tmp_path / "e0", [])
    assert not (tmp_path / "e0").exists()


def cand(cid, task_id="t-1", label="FAIL", klass="near_miss"):
    view = json.dumps({"payload": {"parsed": [], "raw": ""}}).encode()
    return Candidate(cid, task_id, "BFCL v4", label, klass, view, "0" * 64)


def decision(cid, verdict="PASS", vid="sentinel-always_pass__t-1__s0"):
    return {"verifier_id": vid, "task_id": "t-1", "candidate_id": cid, "verdict": verdict,
            "execution_status": "completed", "error": None, "payload_blob": None, "wall_ms": 1}


def test_sentinel_check_needs_exactly_one_row_per_candidate():
    vid = e0.sentinel_id("always_pass", "t-1")
    cands = {"t-1": [cand("c1"), cand("c2")]}
    ok, detail = e0._check_sentinel("always_pass", ["t-1"], cands, {"t-1": []},
                                    {vid: [decision("c1"), decision("c2")]})
    assert ok and detail["candidates"] == 2 and detail["mismatches"] == detail["row_count_mismatches"] == 0

    # A duplicated row would vanish if rows were folded by candidate first.
    ok, detail = e0._check_sentinel("always_pass", ["t-1"], cands, {"t-1": []},
                                    {vid: [decision("c1"), decision("c2"), decision("c1")]})
    assert not ok and detail["mismatches"] == 0
    assert detail["first_row_count_mismatches"] == [{"verifier_id": vid, "rows": 3, "candidates": 2}]

    ok, detail = e0._check_sentinel("always_pass", ["t-1"], cands, {"t-1": []},
                                    {vid: [decision("c1"), decision("c1", "FAIL"), decision("c2")]})
    assert not ok and detail["mismatches"] == 1 and detail["row_count_mismatches"] == 1


@pytest.mark.parametrize("ids,cands", [([], {}), (["t-1"], {"t-1": []})], ids=["no-tasks", "no-candidates"])
def test_sentinel_check_fails_without_candidates(ids, cands):
    ok, detail = e0._check_sentinel("always_pass", ids, cands, {t: [] for t in ids}, {})
    assert not ok and detail["candidates"] == 0


# ---------------------------------------------------------------- CLI


@pytest.fixture
def runs(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    monkeypatch.setattr(paths, "RUNS_DIR", runs)
    return runs


def test_cli_refuses_run_dir_outside_runs_dir(runs, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(e0, "verify_dataset", lambda hf: pytest.fail("must not start"))
    assert e0.main(["--run-dir", str(tmp_path / "elsewhere")]) == 2
    assert "inside" in capsys.readouterr().err
    assert not (tmp_path / "elsewhere").exists()


def test_cli_exits_4_while_the_lock_is_held(runs, monkeypatch, capsys):
    run_dir = runs / "e0"
    run_dir.mkdir(parents=True)
    monkeypatch.setattr(e0, "verify_dataset", lambda hf: pytest.fail("must not start"))
    with open(run_dir / ".replay.lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert e0.main(["--run-dir", str(run_dir)]) == 4
    assert ".replay.lock" in capsys.readouterr().err


@pytest.mark.parametrize("passed,code", [(True, 0), (False, 1)])
def test_cli_exit_code_and_summary(runs, monkeypatch, capsys, passed, code):
    calls = []

    def fake_run_e0(rd, task_ids=None, *, workers):
        with open(rd / ".replay.lock", "a") as probe, pytest.raises(BlockingIOError):
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        calls.append(("run_e0", rd, task_ids, workers))
        return {"passed": passed, "task_ids": task_ids, "checks": [
            {"name": "counts", "passed": True, "detail": {"tasks": 95}},
            {"name": "always_pass", "passed": passed, "detail": {"mismatches": 0 if passed else 3}}]}

    monkeypatch.setattr(e0, "verify_dataset", lambda hf: pytest.fail("run_e0 verifies the dataset, main does not"))
    monkeypatch.setattr(e0, "run_e0", fake_run_e0)
    assert e0.main(["--run-dir", str(runs / "e0"), "--tasks", "t-1, t-2"]) == code
    assert calls == [("run_e0", (runs / "e0").resolve(), ["t-1", "t-2"], 8)]
    out = capsys.readouterr().out
    assert ("passed: true" if passed else "passed: false") in out
    assert "always_pass" in out and "counts" in out


@pytest.mark.parametrize("tasks", ["", ",", " , "])
def test_cli_refuses_an_empty_task_list(runs, monkeypatch, capsys, tasks):
    monkeypatch.setattr(e0, "run_e0", lambda *a, **kw: pytest.fail("must not start"))
    assert e0.main(["--run-dir", str(runs / "e0"), "--tasks", tasks]) == 2
    assert "no task ids" in capsys.readouterr().err
    assert not (runs / "e0").exists()


def test_cli_verifies_the_dataset_once_and_reports_a_failure(runs, monkeypatch, capsys):
    calls = []

    def corrupt(hf):
        calls.append(hf)
        raise DatasetIntegrityError("sha256 mismatch: data/candidates.parquet")

    monkeypatch.setattr(e0, "verify_dataset", corrupt)
    assert e0.main(["--run-dir", str(runs / "e0")]) == 1
    assert calls == [paths.DATA_DIR / "hf"]
    report = json.loads((runs / "e0/analysis/e0/e0_report.json").read_text())
    assert report["passed"] is False and [c["name"] for c in report["checks"]] == CHECK_NAMES
    first, *rest = report["checks"]
    assert first == {"name": "dataset_integrity", "passed": False,
                     "detail": {"error": "sha256 mismatch: data/candidates.parquet"}}
    assert all(not c["passed"] and "skipped" in c["detail"] for c in rest)
    assert not (runs / "e0/verifiers.jsonl").exists()  # nothing was built or replayed
    assert "FAIL  dataset_integrity" in capsys.readouterr().out


def test_cli_exits_5_when_the_replay_preflight_fails(runs, monkeypatch, capsys):
    def broken_host(rd, task_ids=None, *, workers):
        raise ReplayInfraError("replay preflight on t-1: the always_pass sentinel gave 0/36 PASS")

    monkeypatch.setattr(e0, "run_e0", broken_host)
    assert e0.main(["--run-dir", str(runs / "e0")]) == 5
    err = capsys.readouterr().err
    assert "replay preflight on t-1" in err and "no verifier was replayed" in err


def test_cli_refuses_a_generation_run_dir(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(e0, "verify_dataset", lambda hf: pytest.fail("must not start"))
    run_dir = tmp_path / "runs" / "pilot"
    RunStore(run_dir).init({"exp_a": {}})
    assert e0.main(["--run-dir", str(run_dir)]) == 2
    assert "run.json" in capsys.readouterr().err
    assert not (run_dir / "analysis").exists() and RunStore(run_dir).rows("verifiers") == []
