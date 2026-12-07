"""Bundle and bridge checks that need neither the dataset nor bubblewrap."""
import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsiv import paths
from rsiv.data.vb_dataset import Task
from rsiv.data.views import SMOKE_CANDIDATE_ID, build_smoke_views
from rsiv.replay import bridge
from rsiv.replay.bridge import ReplayInfraError, default_deny_roots, replay
from rsiv.replay.bundle import write_bundle

SPEC = b'{"problem_statement": "Call ping() once."}'
TASK = Task("t-1", "src-1", "BFCL v4", "tool_call", SPEC, hashlib.sha256(SPEC).hexdigest())


def test_write_bundle_writes_exactly_two_files(tmp_path):
    b = write_bundle(tmp_path / "b", "print(1)\n", TASK, {"model": "m"})
    assert b == tmp_path / "b"
    assert sorted(p.name for p in b.iterdir()) == ["checker.py", "manifest.json"]
    assert json.loads((b / "manifest.json").read_text())["harness"] == {"model": "m"}
    assert [p.name for p in tmp_path.iterdir()] == ["b"]


def test_write_bundle_unserialisable_harness_leaves_nothing(tmp_path):
    with pytest.raises(TypeError):
        write_bundle(tmp_path / "b", "print(1)\n", TASK, {"bad": object()})
    assert list(tmp_path.iterdir()) == []


def test_write_bundle_failed_write_leaves_nothing(tmp_path, monkeypatch):
    def disk_full(self, *a, **kw):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "write_text", disk_full)
    with pytest.raises(OSError, match="No space"):
        write_bundle(tmp_path / "b", "print(1)\n", TASK, {})
    assert list(tmp_path.iterdir()) == []


def test_write_bundle_refuses_existing_dest(tmp_path):
    dest = tmp_path / "b"
    dest.mkdir()
    (dest / "keep").write_text("x")
    with pytest.raises(FileExistsError):
        write_bundle(dest, "print(1)\n", TASK, {})
    assert [p.name for p in dest.iterdir()] == ["keep"]
    assert [p.name for p in tmp_path.iterdir()] == ["b"]


def test_default_deny_roots_always_include_runs_dir(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    monkeypatch.setattr(paths, "RUNS_DIR", runs)
    assert runs in default_deny_roots()
    assert runs.is_dir()


AUDIT = {"task": "t-1", "candidate": SMOKE_CANDIDATE_ID, "verifier_payload_untrusted": {"verdict": "FAIL"}}


def row(**over):
    r = {"task_handle": "t-1", "candidate_handle": SMOKE_CANDIDATE_ID, "verdict": "FAIL",
         "execution_status": "completed", "error": None, "wall_clock_ms": 5,
         "decision_audit": {"file": "a.json", "sha256": None}}
    r.update(over)
    return r


def fake_runner(the_row: dict, audit_bytes: bytes | None):
    """Stands in for the vendored runner: writes one row and (optionally) its audit file."""
    def run(argv, **kw):
        out = Path(argv[argv.index("--out") + 1])
        audit_root = Path(f"{out}.decisions")
        audit_root.mkdir()
        r = json.loads(json.dumps(the_row))
        if audit_bytes is not None:
            (audit_root / "a.json").write_bytes(audit_bytes)
            if isinstance(r.get("decision_audit"), dict) and r["decision_audit"].get("sha256") is None:
                r["decision_audit"]["sha256"] = hashlib.sha256(audit_bytes).hexdigest()
        out.write_text(json.dumps(r) + "\n")
        return subprocess.CompletedProcess(argv, 0)
    return SimpleNamespace(run=run, DEVNULL=subprocess.DEVNULL, STDOUT=subprocess.STDOUT)


def replay_with(tmp_path, monkeypatch, the_row, audit_bytes):
    monkeypatch.setattr(bridge, "subprocess", fake_runner(the_row, audit_bytes))
    views = build_smoke_views(tmp_path / "views", TASK)
    b = write_bundle(tmp_path / "b", "print(1)\n", TASK, {})
    return replay(b, "t-1", views, tmp_path / "out.jsonl", [tmp_path])


def test_fake_runner_positive_control(tmp_path, monkeypatch):
    [d] = replay_with(tmp_path, monkeypatch, row(), json.dumps(AUDIT).encode())
    assert (d.candidate_id, d.verdict, d.payload) == (SMOKE_CANDIDATE_ID, "FAIL", {"verdict": "FAIL"})


@pytest.mark.parametrize("the_row,audit_bytes", [
    pytest.param(row(), None, id="audit-file-missing"),
    pytest.param(row(), b"{not json", id="audit-not-json"),
    pytest.param(row(), json.dumps({"task": "t-1", "candidate": SMOKE_CANDIDATE_ID}).encode(), id="audit-key-missing"),
    pytest.param({k: v for k, v in row().items() if k != "wall_clock_ms"}, json.dumps(AUDIT).encode(),
                 id="row-field-missing"),
    pytest.param(row(decision_audit=None), json.dumps(AUDIT).encode(), id="row-audit-null"),
])
def test_unreadable_runner_output_is_infra_error(tmp_path, monkeypatch, the_row, audit_bytes):
    with pytest.raises(ReplayInfraError):
        replay_with(tmp_path, monkeypatch, the_row, audit_bytes)
