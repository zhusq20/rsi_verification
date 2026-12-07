"""Replay orchestrator: replay_all over a run dir's delivered verifiers, and its CLI."""
import fcntl
import hashlib
import json
import threading
import time
from collections import defaultdict
from pathlib import Path

import pytest

from rsiv import paths
from rsiv.data.vb_dataset import Task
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
    """Stands in for bridge.replay. `fail` maps a verifier id (or "*") to how many of its replays raise
    ReplayInfraError before one succeeds; sentinel-check bundles are keyed "sentinel"."""

    def __init__(self, fail=None, delay=0.0):
        self.fail = dict(fail or {})
        self.delay = delay
        self.calls = []  # (key, task_id, bundle, out, deny_roots)
        self.inflight = self.peak = 0
        self.lock = threading.Lock()

    @staticmethod
    def key(bundle: Path) -> str:
        if "sentinel_checks" in bundle.parts:
            assert (bundle / "checker.py").read_text() == SOURCES["always_pass"]
            return "sentinel"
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
        if key == "sentinel":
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


def test_decision_rows(store, monkeypatch, no_sentinel):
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
    [(key, task_id, bundle, out, deny)] = fake.calls
    assert (key, task_id, bundle) == (vid, "t-1", store.bundle_dir(vid) / "final")
    assert out == store.run_dir / "replays" / f"{vid}.jsonl"
    assert paths.RUNS_DIR in deny
    assert store.rows("replay_errors") == [] and no_sentinel == []


def test_failed_verifier_is_retried_with_fresh_path(store, monkeypatch, no_sentinel):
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
    assert sorted(fake.keys()) == sorted([ok, bad, bad, bad])
    decisions = store.rows("decisions")
    assert [r["verifier_id"] for r in decisions] == [ok, ok, bad, bad]  # each verifier's rows complete, together
    assert len(store.rows("replay_errors")) == 2

    assert run.replay_all(store.run_dir, views=Path("/views")) == 0
    assert len(fake.calls) == 4 and len(store.rows("decisions")) == 4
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

    # The host breaks: the sentinel fails too. The cache lives for one call only, so it is re-run.
    fake.fail["*"] = 99
    assert run.replay_all(store.run_dir, views=Path("/views"), workers=4) == 0
    assert len([x for x in fake.calls if x[0] == "sentinel"]) == 4
    later = store.rows("replay_errors")[3:]
    assert sorted(e["verifier_id"] for e in later) == sorted([a, b, c])
    assert all(e["sentinel_ok"] is False and e["attempt"] == 2 for e in later)
    assert store.rows("decisions") == []


def test_workers_bound_parallel_replays(store, monkeypatch, no_sentinel):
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
