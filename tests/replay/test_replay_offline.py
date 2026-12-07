"""Bundle and bridge checks that need neither the dataset nor bubblewrap."""
import hashlib
import json
import subprocess
import time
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


def fake_runner(the_row: dict, audit_bytes: bytes | None, seen: dict | None = None):
    """Stands in for the vendored runner: writes one row and (optionally) its audit file.

    Records subprocess.run's keyword arguments in `seen`. Like the runner, it writes non-ASCII
    characters raw (json.dumps ensure_ascii=False), U+2028 and U+0085 included.
    """
    def run(argv, **kw):
        if seen is not None:
            seen.update(kw)
        out = Path(argv[argv.index("--out") + 1])
        audit_root = Path(f"{out}.decisions")
        audit_root.mkdir()
        r = json.loads(json.dumps(the_row))
        if audit_bytes is not None:
            (audit_root / "a.json").write_bytes(audit_bytes)
            if isinstance(r.get("decision_audit"), dict) and r["decision_audit"].get("sha256") is None:
                r["decision_audit"]["sha256"] = hashlib.sha256(audit_bytes).hexdigest()
        out.write_text(json.dumps(r, ensure_ascii=False) + "\n", encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0)
    return SimpleNamespace(run=run, DEVNULL=subprocess.DEVNULL, STDOUT=subprocess.STDOUT,
                           TimeoutExpired=subprocess.TimeoutExpired)


def replay_with(tmp_path, monkeypatch, the_row, audit_bytes, seen=None):
    monkeypatch.setattr(bridge, "subprocess", fake_runner(the_row, audit_bytes, seen))
    views = build_smoke_views(tmp_path / "views", TASK)
    b = write_bundle(tmp_path / "b", "print(1)\n", TASK, {})
    return replay(b, "t-1", views, tmp_path / "out.jsonl", [tmp_path])


def test_fake_runner_positive_control(tmp_path, monkeypatch):
    seen = {}
    [d] = replay_with(tmp_path, monkeypatch, row(), json.dumps(AUDIT).encode(), seen)
    assert (d.candidate_id, d.verdict, d.payload) == (SMOKE_CANDIDATE_ID, "FAIL", {"verdict": "FAIL"})
    assert seen["timeout"] == 120 + 60 * 1  # one candidate


def test_errored_row_has_no_verdict(tmp_path, monkeypatch):
    the_row = row(verdict=None, execution_status="error", error="NONZERO_EXIT(1): boom")
    [d] = replay_with(tmp_path, monkeypatch, the_row,
                      json.dumps({**AUDIT, "verifier_payload_untrusted": None}).encode())
    assert (d.verdict, d.execution_status, d.payload) == (None, "error", None)


@pytest.mark.parametrize("row_verdict,payload", [
    pytest.param("FAIL", {"verdict": "PASS"}, id="payload-passes-row-fails"),
    pytest.param("PASS", None, id="row-passes-without-payload"),
    pytest.param(None, {"verdict": "FAIL"}, id="payload-verdict-row-none"),
])
def test_row_verdict_must_match_audited_payload(tmp_path, monkeypatch, row_verdict, payload):
    audit = json.dumps({**AUDIT, "verifier_payload_untrusted": payload}).encode()
    with pytest.raises(ReplayInfraError, match="verdict"):
        replay_with(tmp_path, monkeypatch, row(verdict=row_verdict), audit)


def test_runner_timeout_is_infra_error(tmp_path, monkeypatch):
    hang = tmp_path / "hang.py"
    hang.write_text("import time\ntime.sleep(60)\n")
    monkeypatch.setattr(bridge, "RUNNER", hang)
    monkeypatch.setattr(bridge, "RUNNER_TIMEOUT_BASE_S", 0.5)
    monkeypatch.setattr(bridge, "RUNNER_TIMEOUT_PER_CANDIDATE_S", 0)
    views = build_smoke_views(tmp_path / "views", TASK)
    b = write_bundle(tmp_path / "b", "print(1)\n", TASK, {})
    started = time.monotonic()
    with pytest.raises(ReplayInfraError, match="timed out"):
        replay(b, "t-1", views, tmp_path / "out.jsonl", [tmp_path])
    assert time.monotonic() - started < 30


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


def test_line_separators_inside_a_row_are_not_line_breaks(tmp_path, monkeypatch):
    # A checker's stderr tail can hold U+2028, U+2029 or U+0085, which str.splitlines treats as line ends.
    error = "NONZERO_EXIT(1): bad\u2028line\u2029para\x85nel"
    the_row = row(verdict=None, execution_status="error", error=error)
    [d] = replay_with(tmp_path, monkeypatch, the_row,
                      json.dumps({**AUDIT, "verifier_payload_untrusted": None}).encode())
    assert (d.execution_status, d.error) == ("error", error)


def test_read_rows_splits_on_newline_only(tmp_path):
    out = tmp_path / "rows.jsonl"
    rows = [{"a": "x\u2028y"}, {"b": "\x85"}]
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    assert bridge._read_rows(out) == rows
    out.write_text("", encoding="utf-8")
    assert bridge._read_rows(out) == []
    out.write_text('{"a": 1}\n\n', encoding="utf-8")
    assert bridge._read_rows(out) is None   # a blank line is not a row


@pytest.mark.parametrize("breakage", ["missing", "manifest-not-json", "manifest-no-entrypoint"])
def test_unreadable_bundle_is_infra_error(tmp_path, monkeypatch, breakage):
    monkeypatch.setattr(bridge, "subprocess", fake_runner(row(), json.dumps(AUDIT).encode()))
    views = build_smoke_views(tmp_path / "views", TASK)
    b = write_bundle(tmp_path / "b", "print(1)\n", TASK, {})
    if breakage == "missing":
        b = tmp_path / "gone"
    elif breakage == "manifest-not-json":
        (b / "manifest.json").write_text("{torn")
    else:
        (b / "manifest.json").write_text("{}")
    with pytest.raises(ReplayInfraError, match="unreadable bundle"):
        replay(b, "t-1", views, tmp_path / "out.jsonl", [tmp_path])
    assert not (tmp_path / "out.jsonl").exists()
