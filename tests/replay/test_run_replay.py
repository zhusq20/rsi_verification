"""Replay orchestrator: replay_all over a run dir's delivered verifiers, and its CLI."""
import fcntl
import hashlib
import json
import shutil
import threading
import time
from collections import defaultdict
from pathlib import Path

import pytest

from rsiv import paths
from rsiv.data.vb_dataset import DatasetIntegrityError, Task
from rsiv.data.views import build_smoke_views
from rsiv.replay import run
from rsiv.replay.bridge import Decision, ReplayInfraError
from rsiv.replay.bundle import write_bundle
from rsiv.replay.sentinels import SOURCES
from rsiv.store import RunStore

DECISION_FIELDS = ["verifier_id", "task_id", "candidate_id", "verdict", "execution_status", "error",
                   "payload_blob", "wall_ms"]
ERROR_FIELDS = ["verifier_id", "task_id", "error", "attempt", "sentinel_ok"]
SPEC = b'{"problem_statement": "Call ping() once."}'
TASK = Task("t-1", "src-1", "BFCL v4", "tool_call", SPEC, hashlib.sha256(SPEC).hexdigest())
TASK2 = Task("t-2", "src-2", "ACEBench", "tool_call", SPEC, hashlib.sha256(SPEC).hexdigest())
PAYLOAD = {"schema_version": "1.0", "verdict": "PASS", "score": None, "confidence": None,
           "checks": [{"name": "é"}]}
BWRAP_ERROR = "runner exited 1 on t-1: bwrap: setting up uid map: Permission denied"


def add_verifier(store, name, task, source=None, delivered=True):
    vid = f"{name}__{task.task_id}__s0"
    bundle = None
    if delivered:
        bundle = write_bundle(store.bundle_dir(vid) / "final", source or SOURCES[name], task, {"model": name})
    store.append("verifiers", {
        "verifier_id": vid, "model": name, "family": "sentinel", "task_id": task.task_id, "split": "dev",
        "slot": 0, "delivered": delivered, "failure_reason": None if delivered else "no_code_block",
        "draws_used": 1, "repaired": False, "bundle_path": str(bundle) if bundle else None,
        "checker_sha": None, "attempt_id": "test"})
    return vid


class FakeReplay:
    """Stands in for bridge.replay. `fail` maps a key (or "*") to how many of its replays raise
    ReplayInfraError before one succeeds. A verifier's key is its id; host checks under
    run_dir/sentinel_checks/ are keyed "preflight" or "sentinel" (the per-task check)."""

    def __init__(self, fail=None, delay=0.0):
        self.fail = dict(fail or {})
        self.delay = delay
        self.calls = []  # (key, task_id, bundle, out, deny_roots)
        self.inflight = self.peak = 0
        self.lock = threading.Lock()

    @staticmethod
    def key(bundle: Path) -> str:
        if "sentinel_checks" in bundle.parts:
            assert (bundle / "checker.py").read_text() == run.HOST_CHECK_SOURCE == SOURCES["always_pass"]
            below = bundle.parts[bundle.parts.index("sentinel_checks") + 1]
            return "preflight" if below.startswith("preflight-") else "sentinel"
        return bundle.parent.name  # bundle_dir(<verifier_id>)/final

    def __call__(self, bundle, task_id, views, out, deny_roots):
        bundle, out = Path(bundle), Path(out)
        key = self.key(bundle)
        with self.lock:
            self.calls.append((key, task_id, bundle, out, list(deny_roots)))
            self.inflight += 1
            self.peak = max(self.peak, self.inflight)
            left = self.fail.get(key, self.fail.get("*", 0))
            if left:
                self.fail[key] = left - 1 if key in self.fail else left
        out.write_text("")  # as the runner does: the path is in use from now on
        time.sleep(self.delay)
        with self.lock:
            self.inflight -= 1
        if left:
            raise ReplayInfraError(BWRAP_ERROR)
        passed = Decision("c1", "PASS", "completed", None, PAYLOAD, 3)
        if key in ("preflight", "sentinel"):
            return [passed]
        return [passed, Decision("c2", None, "error", "NONZERO_EXIT(1): boom", None, 4)]

    def keys(self):
        return [c[0] for c in self.calls]


@pytest.fixture
def store(tmp_path):
    return RunStore(tmp_path / "run")


@pytest.fixture
def no_sentinel(monkeypatch):
    calls = []

    def check(store, task_id, views, deny_roots):
        calls.append(task_id)
        return True

    monkeypatch.setattr(run, "_sentinel_check", check)
    return calls


@pytest.fixture
def synthetic_tasks(monkeypatch):
    """The host checks bundle TASK and TASK2 instead of looking them up in the dataset."""
    monkeypatch.setattr(run, "_task", {t.task_id: t for t in (TASK, TASK2)}.__getitem__)


def test_decision_rows(store, monkeypatch, no_sentinel, synthetic_tasks):
    fake = FakeReplay()
    monkeypatch.setattr(run, "replay", fake)
    vid = add_verifier(store, "always_pass", TASK)
    add_verifier(store, "always_fail", TASK, delivered=False)
    assert run.replay_all(store.run_dir, views=Path("/views")) == 1
    rows = store.rows("decisions")
    assert [list(r) for r in rows] == [DECISION_FIELDS] * 2
    blob = store.put_text(json.dumps(PAYLOAD, ensure_ascii=False, sort_keys=True))
    assert rows == [
        {"verifier_id": vid, "task_id": "t-1", "candidate_id": "c1", "verdict": "PASS",
         "execution_status": "completed", "error": None, "payload_blob": blob, "wall_ms": 3},
        {"verifier_id": vid, "task_id": "t-1", "candidate_id": "c2", "verdict": None,
         "execution_status": "error", "error": "NONZERO_EXIT(1): boom", "payload_blob": None, "wall_ms": 4}]
    assert json.loads(store.get_text(blob)) == PAYLOAD
    preflight, (key, task_id, bundle, out, deny) = fake.calls
    assert preflight[:2] == ("preflight", "t-1")
    assert preflight[2].parent.parent == store.run_dir / "sentinel_checks"
    assert preflight[3].parent == preflight[2].parent
    assert (key, task_id, bundle) == (vid, "t-1", store.bundle_dir(vid) / "final")
    assert out == store.run_dir / "replays" / f"{vid}.jsonl"
    assert paths.RUNS_DIR in deny and preflight[4] == deny
    assert store.rows("replay_errors") == [] and no_sentinel == []


def test_failed_preflight_replays_nothing(store, monkeypatch, no_sentinel, synthetic_tasks):
    vid = add_verifier(store, "always_pass", TASK2)
    add_verifier(store, "always_fail", TASK)
    fake = FakeReplay(fail={"preflight": 1})
    monkeypatch.setattr(run, "replay", fake)
    with pytest.raises(ReplayInfraError, match="preflight on t-2"):
        run.replay_all(store.run_dir, views=Path("/views"))
    assert fake.keys() == ["preflight"] and fake.calls[0][1] == "t-2"  # the first pending verifier's task
    assert store.rows("decisions") == [] and store.rows("replay_errors") == [] and no_sentinel == []
    assert not (store.run_dir / "replays").exists()

    assert run.replay_all(store.run_dir, views=Path("/views")) == 2
    assert fake.keys()[1] == "preflight" and sorted(fake.keys()[2:]) == sorted([vid, "always_fail__t-1__s0"])
    assert run.replay_all(store.run_dir, views=Path("/views")) == 0  # nothing pending: no preflight either
    assert len(fake.calls) == 4


def test_failed_verifier_is_retried_with_fresh_path(store, monkeypatch, no_sentinel, synthetic_tasks):
    ok = add_verifier(store, "always_fail", TASK)
    bad = add_verifier(store, "crash", TASK)
    fake = FakeReplay(fail={bad: 2})
    monkeypatch.setattr(run, "replay", fake)

    assert run.replay_all(store.run_dir, views=Path("/views")) == 1
    assert {r["verifier_id"] for r in store.rows("decisions")} == {ok}
    [e1] = store.rows("replay_errors")
    assert list(e1) == ERROR_FIELDS
    assert e1 == {"verifier_id": bad, "task_id": "t-1", "error": BWRAP_ERROR, "attempt": 1, "sentinel_ok": True}

    assert run.replay_all(store.run_dir, views=Path("/views")) == 0
    assert [e["attempt"] for e in store.rows("replay_errors")] == [1, 2]

    assert run.replay_all(store.run_dir, views=Path("/views")) == 1
    assert [c[3].name for c in fake.calls if c[0] == bad] == [f"{bad}.jsonl", f"{bad}.r1.jsonl", f"{bad}.r2.jsonl"]
    assert sorted(fake.keys()) == sorted([ok, bad, bad, bad] + ["preflight"] * 3)
    decisions = store.rows("decisions")
    assert [r["verifier_id"] for r in decisions] == [ok, ok, bad, bad]  # each verifier's rows complete, together
    assert len(store.rows("replay_errors")) == 2

    assert run.replay_all(store.run_dir, views=Path("/views")) == 0
    assert len(fake.calls) == 7 and len(store.rows("decisions")) == 4
    assert no_sentinel == ["t-1", "t-1"]  # once per failing replay_all call


@pytest.mark.needs_data
def test_sentinel_check_is_cached_per_task_and_kept_out_of_decisions(store, monkeypatch, two_tasks):
    t1, t2 = two_tasks
    a, b = add_verifier(store, "crash", t1), add_verifier(store, "malformed", t1)
    c = add_verifier(store, "always_fail", t2)
    fake = FakeReplay(fail={a: 9, b: 9, c: 9}, delay=0.05)
    monkeypatch.setattr(run, "replay", fake)

    assert run.replay_all(store.run_dir, views=Path("/views"), workers=4) == 0
    sentinel = [x for x in fake.calls if x[0] == "sentinel"]
    assert sorted(x[1] for x in sentinel) == sorted([t1.task_id, t2.task_id])
    for _, task_id, bundle, out, _ in sentinel:
        root = store.run_dir / "sentinel_checks" / task_id
        assert root in bundle.parents and root in out.parents
        assert json.loads((bundle / "manifest.json").read_text())["generation_inputs"]["task_spec_sha256"] == next(
            t.spec_sha256 for t in two_tasks if t.task_id == task_id)
    errors = store.rows("replay_errors")
    assert sorted(e["verifier_id"] for e in errors) == sorted([a, b, c])
    assert all(e["sentinel_ok"] is True and e["attempt"] == 1 for e in errors)
    assert store.rows("decisions") == []

    # The host breaks after the preflight: the per-task sentinel fails too. The cache lives for one
    # call only, so it is re-run.
    fake.fail["sentinel"] = 99
    assert run.replay_all(store.run_dir, views=Path("/views"), workers=4) == 0
    assert len([x for x in fake.calls if x[0] == "sentinel"]) == 4
    later = store.rows("replay_errors")[3:]
    assert sorted(e["verifier_id"] for e in later) == sorted([a, b, c])
    assert all(e["sentinel_ok"] is False and e["attempt"] == 2 for e in later)
    assert store.rows("decisions") == []


def test_workers_bound_parallel_replays(store, monkeypatch, no_sentinel, synthetic_tasks):
    fake = FakeReplay(delay=0.1)
    monkeypatch.setattr(run, "replay", fake)
    for name in ("always_pass", "always_fail", "crash", "malformed"):
        for task in (TASK, TASK2):
            add_verifier(store, name, task)
    assert run.replay_all(store.run_dir, views=Path("/views"), workers=3) == 8
    assert fake.peak == 3
    rows = store.rows("decisions")
    by_vid = defaultdict(list)
    for i, r in enumerate(rows):
        by_vid[r["verifier_id"]].append(i)
    assert len(by_vid) == 8 and all(ix == list(range(ix[0], ix[0] + 2)) for ix in by_vid.values())


def test_moved_or_relative_bundle_path_falls_back_to_the_store(store, monkeypatch, no_sentinel, synthetic_tasks):
    fake = FakeReplay()
    monkeypatch.setattr(run, "replay", fake)
    moved = add_verifier(store, "always_pass", TASK)
    relative = add_verifier(store, "always_fail", TASK)
    rows = store.rows("verifiers")
    rows[0]["bundle_path"] = "/old/location/of/the/run/bundles/x/final"   # the run dir was moved
    rows[1]["bundle_path"] = f"bundles/{relative}/final"
    (store.run_dir / "verifiers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert run.replay_all(store.run_dir, views=Path("/views")) == 2
    bundles = {c[0]: c[2] for c in fake.calls if c[0] != "preflight"}
    assert bundles == {moved: store.bundle_dir(moved) / "final", relative: store.bundle_dir(relative) / "final"}


def test_missing_bundle_is_a_replay_error_not_an_abort(store, monkeypatch, no_sentinel, synthetic_tasks, tmp_path):
    # The real bridge: an unreadable bundle fails before the runner starts, so no sandbox is needed.
    monkeypatch.setattr(run, "_preflight", lambda *a: None)
    views = build_smoke_views(tmp_path / "views", TASK)
    gone = add_verifier(store, "always_pass", TASK)
    shutil.rmtree(store.bundle_dir(gone))
    assert run.replay_all(store.run_dir, views=views) == 0
    [e] = store.rows("replay_errors")
    assert (e["verifier_id"], e["attempt"], e["sentinel_ok"]) == (gone, 1, True)
    assert "unreadable bundle" in e["error"]
    assert store.rows("decisions") == []


def task_cands(cands, t):
    return [c for c in cands if c.task_id == t.task_id]


@pytest.mark.needs_data
@pytest.mark.needs_bwrap
def test_replay_all_and_resume(store, two_tasks, cands, views):
    t1, t2 = two_tasks
    passing = add_verifier(store, "always_pass", t1)
    crashing = add_verifier(store, "crash", t2)
    add_verifier(store, "always_fail", t1, delivered=False)
    assert run.replay_all(store.run_dir, views) == 2
    rows = store.rows("decisions")
    assert len(rows) == len(task_cands(cands, t1)) + len(task_cands(cands, t2))
    by_vid = defaultdict(dict)
    for r in rows:
        by_vid[r["verifier_id"]][r["candidate_id"]] = r
    assert set(by_vid[passing]) == {c.candidate_id for c in task_cands(cands, t1)}
    assert set(by_vid[crashing]) == {c.candidate_id for c in task_cands(cands, t2)}
    for r in by_vid[passing].values():
        assert (r["task_id"], r["verdict"], r["execution_status"], r["error"]) == (
            t1.task_id, "PASS", "completed", None)
        assert json.loads(store.get_text(r["payload_blob"]))["verdict"] == "PASS"
    for r in by_vid[crashing].values():
        assert (r["task_id"], r["verdict"], r["execution_status"], r["payload_blob"]) == (
            t2.task_id, None, "error", None)
        assert r["error"].startswith("NONZERO_EXIT")
    assert store.rows("replay_errors") == []
    assert run.replay_all(store.run_dir, views) == 0
    assert len(store.rows("decisions")) == len(rows)


@pytest.mark.needs_data
@pytest.mark.needs_bwrap
def test_infra_error_isolated(store, two_tasks, cands, views):
    t = two_tasks[0]
    healthy = add_verifier(store, "always_fail", t)
    stale = add_verifier(store, "always_pass", t)
    mf = store.bundle_dir(stale) / "final" / "manifest.json"
    m = json.loads(mf.read_text())
    m["generation_inputs"]["task_spec_sha256"] = "0" * 64
    mf.write_text(json.dumps(m))

    assert run.replay_all(store.run_dir, views) == 1
    [e] = store.rows("replay_errors")
    assert (e["verifier_id"], e["task_id"], e["attempt"]) == (stale, t.task_id, 1)
    assert "stale_generation" in e["error"]
    assert e["sentinel_ok"] is True  # the host ran the always_pass sentinel fine: the bundle is at fault
    rows = store.rows("decisions")
    assert {r["verifier_id"] for r in rows} == {healthy} and len(rows) == len(task_cands(cands, t))
    [check] = (store.run_dir / "sentinel_checks" / t.task_id).iterdir()
    assert (check / "bundle" / "checker.py").read_text() == SOURCES["always_pass"]
    assert len(list(check.glob("*.jsonl"))) == 1


@pytest.mark.needs_data
@pytest.mark.needs_bwrap
def test_failing_preflight_writes_no_rows(store, two_tasks, views, monkeypatch):
    # A host fault the runner does not classify as infrastructure turns every candidate into an
    # error, as an always-FAIL "known good" checker turns every verdict into FAIL: nothing is recorded.
    t = two_tasks[0]
    add_verifier(store, "always_pass", t)
    monkeypatch.setattr(run, "HOST_CHECK_SOURCE", SOURCES["always_fail"])
    with pytest.raises(ReplayInfraError, match=f"preflight on {t.task_id}"):
        run.replay_all(store.run_dir, views)
    assert store.rows("decisions") == [] and store.rows("replay_errors") == []
    assert not (store.run_dir / "replays").exists()
    [pre] = (store.run_dir / "sentinel_checks").iterdir()
    assert pre.name.startswith("preflight-")
    assert (pre / "bundle" / "checker.py").read_text() == SOURCES["always_fail"]


# ---------------------------------------------------------------- CLI


@pytest.fixture
def runs(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    monkeypatch.setattr(paths, "RUNS_DIR", runs)
    return runs


@pytest.mark.parametrize("where", ["outside", "runs-itself", "dotdot"])
def test_cli_refuses_run_dir_outside_runs_dir(runs, tmp_path, monkeypatch, capsys, where):
    monkeypatch.setattr(run, "verify_dataset", lambda hf: pytest.fail("must not start"))
    run_dir = {"outside": tmp_path / "elsewhere", "runs-itself": runs,
               "dotdot": runs / "x" / ".." / ".." / "elsewhere"}[where]
    run_dir.mkdir(parents=True, exist_ok=True)
    assert run.main(["--run-dir", str(run_dir)]) == 2
    assert "inside" in capsys.readouterr().err
    assert not (run_dir / run.LOCK_NAME).exists()


def test_cli_exits_4_while_the_lock_is_held(runs, monkeypatch, capsys):
    run_dir = runs / "r"
    run_dir.mkdir(parents=True)
    monkeypatch.setattr(run, "verify_dataset", lambda hf: pytest.fail("must not start"))
    with open(run_dir / ".replay.lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert run.main(["--run-dir", str(run_dir)]) == 4
    assert ".replay.lock" in capsys.readouterr().err


def test_cli_verifies_dataset_then_replays_under_lock(runs, monkeypatch, capsys):
    run_dir = runs / "r"
    store = RunStore(run_dir)
    vid = add_verifier(store, "always_pass", TASK)
    calls = []

    def fake_replay_all(rd, views=None, workers=None):
        with open(rd / ".replay.lock", "a") as probe, pytest.raises(BlockingIOError):
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        calls.append(("replay_all", rd, workers))
        return 0

    monkeypatch.setattr(run, "verify_dataset", lambda hf: calls.append(("verify", hf)))
    monkeypatch.setattr(run, "replay_all", fake_replay_all)
    assert run.main(["--run-dir", str(run_dir)]) == 3  # the verifier still has no decisions
    assert calls == [("verify", paths.DATA_DIR / "hf"), ("replay_all", run_dir.resolve(), 8)]
    assert "1 delivered verifiers have no decisions" in capsys.readouterr().out

    store.append("decisions", {"verifier_id": vid})
    assert run.main(["--run-dir", str(run_dir)]) == 0


def test_cli_exits_5_when_the_preflight_fails(runs, monkeypatch, capsys):
    run_dir = runs / "r"
    add_verifier(RunStore(run_dir), "always_pass", TASK)

    def broken_host(rd, views=None, workers=None):
        raise ReplayInfraError("replay preflight on t-1: the always_pass sentinel gave 0/1 PASS")

    monkeypatch.setattr(run, "verify_dataset", lambda hf: None)
    monkeypatch.setattr(run, "replay_all", broken_host)
    assert run.main(["--run-dir", str(run_dir)]) == 5
    err = capsys.readouterr().err
    assert "replay preflight on t-1" in err and "no verifier was replayed" in err


def test_cli_dataset_failure_exits_2_without_a_traceback(runs, monkeypatch, capsys):
    run_dir = runs / "r"
    add_verifier(RunStore(run_dir), "always_pass", TASK)

    def corrupt(hf):
        raise DatasetIntegrityError("size mismatch: data/candidates.parquet")

    monkeypatch.setattr(run, "verify_dataset", corrupt)
    monkeypatch.setattr(run, "replay_all", lambda *a, **k: pytest.fail("no replay"))
    assert run.main(["--run-dir", str(run_dir)]) == 2
    err = capsys.readouterr().err
    assert "size mismatch" in err and "Traceback" not in err
