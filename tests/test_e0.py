"""Experiment 0: sentinel checkers with known verdicts gate the measurement apparatus."""
import fcntl
import json

import pytest

from rsiv import e0, paths
from rsiv.replay import sentinels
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

    monkeypatch.setattr(e0, "verify_dataset", lambda hf: calls.append(("verify", hf)))
    monkeypatch.setattr(e0, "run_e0", fake_run_e0)
    assert e0.main(["--run-dir", str(runs / "e0"), "--tasks", "t-1, t-2"]) == code
    assert calls == [("verify", paths.DATA_DIR / "hf"), ("run_e0", (runs / "e0").resolve(), ["t-1", "t-2"], 8)]
    out = capsys.readouterr().out
    assert ("passed: true" if passed else "passed: false") in out
    assert "always_pass" in out and "counts" in out
