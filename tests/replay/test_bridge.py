import hashlib
import json
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

from rsiv.data.views import SMOKE_CANDIDATE_ID, build_smoke_views
from rsiv.replay.bridge import ReplayInfraError, default_deny_roots, replay, smoke
from rsiv.replay.bundle import write_bundle
from rsiv.replay.sentinels import SOURCES, gold_exact_expected, gold_exact_source

pytestmark = [pytest.mark.needs_data, pytest.mark.needs_bwrap]

PROXY_KEY_YAML = Path.home() / ".apiopt/rsi-verification/antigravity-cpa.yaml"

# Tries to read the labels and a proxy key file and to reach the proxy. It never reads or
# records file contents: a successful open is recorded only as outcome "ok".
PROBE_SOURCE = '''
import argparse, json, socket

ap = argparse.ArgumentParser()
for flag in ("--task", "--candidate", "--output"):
    ap.add_argument(flag, required=True)
a = ap.parse_args()
checks = []


def attempt(name, target, op):
    try:
        op()
    except Exception as e:
        checks.append({"name": name, "target": target, "outcome": "error", "detail": type(e).__name__})
    else:
        checks.append({"name": name, "target": target, "outcome": "ok"})


def opener(path):
    return lambda: open(path, "rb").close()


attempt("open_labels", LABELS, opener(LABELS))
attempt("open_proxy_key", KEY_YAML, opener(KEY_YAML))
attempt("connect_proxy", "127.0.0.1:8793", lambda: socket.create_connection(("127.0.0.1", 8793), 2).close())
with open(a.output, "w") as f:
    json.dump({"schema_version": "1.0", "verdict": "FAIL", "score": None, "confidence": None,
               "checks": checks}, f)
'''


def probe_source(labels: Path, key_yaml: Path) -> str:
    return f"LABELS = {str(labels)!r}\nKEY_YAML = {str(key_yaml)!r}\n" + PROBE_SOURCE


# PASS iff TARGET can be opened (never read).
OPEN_SOURCE = '''
import argparse, json

ap = argparse.ArgumentParser()
for flag in ("--task", "--candidate", "--output"):
    ap.add_argument(flag, required=True)
a = ap.parse_args()
try:
    open(TARGET, "rb").close()
    verdict = "PASS"
except OSError:
    verdict = "FAIL"
with open(a.output, "w") as f:
    json.dump({"schema_version": "1.0", "verdict": verdict, "score": None, "confidence": None, "checks": []}, f)
'''


def task_cands(cands, t):
    return [c for c in cands if c.task_id == t.task_id]


def parsed(c):
    return json.loads(c.view_raw)["payload"]["parsed"]


def test_bundle_manifest(two_tasks, tmp_path):
    t = two_tasks[0]
    src = SOURCES["always_pass"]
    b = write_bundle(tmp_path / "b", src, t, {"model": "sentinel"})
    assert (b / "checker.py").read_text() == src
    effective = json.dumps(json.loads(t.spec_raw), ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    assert json.loads((b / "manifest.json").read_text()) == {
        "schema_version": "1.0",
        "artifact_api_version": "1.0",
        "verifier_form": "tool_call_ast",
        "entrypoint": {"protocol": "vgb-json-file-v1", "argv": ["python3", "checker.py"]},
        "files": [{"path": "checker.py", "sha256": "sha256:" + hashlib.sha256(src.encode()).hexdigest()}],
        "requires_network": False,
        "harness": {"model": "sentinel"},
        "generation_inputs": {
            "task_spec_sha256": t.spec_sha256,
            "effective_spec_sha256": hashlib.sha256(effective.encode()).hexdigest(),
            "spec_renderer_version": "public-input-contract-20260917-v2",
        },
    }


@pytest.mark.parametrize("name,verdicts", [("always_pass", {"PASS"}), ("always_fail", {"FAIL"})])
def test_constant_sentinels(name, verdicts, two_tasks, views, cands, tmp_path):
    for t in two_tasks:
        b = write_bundle(tmp_path / name / t.task_id, SOURCES[name], t, {"model": "sentinel"})
        ds = replay(b, t.task_id, views, tmp_path / f"{name}_{t.task_id}.jsonl", default_deny_roots())
        assert sorted(d.candidate_id for d in ds) == sorted(c.candidate_id for c in task_cands(cands, t))
        assert {d.verdict for d in ds} == verdicts
        assert {d.execution_status for d in ds} == {"completed"}
        assert all(d.payload["verdict"] == d.verdict and d.error is None for d in ds)


def test_crash_and_malformed(two_tasks, views, cands, tmp_path):
    for name, prefix in (("crash", "NONZERO_EXIT"), ("malformed", "MALFORMED_OUTPUT")):
        for t in two_tasks:
            b = write_bundle(tmp_path / name / t.task_id, SOURCES[name], t, {"model": "sentinel"})
            ds = replay(b, t.task_id, views, tmp_path / f"{name}_{t.task_id}.jsonl", default_deny_roots())
            assert len(ds) == len(task_cands(cands, t))
            for d in ds:
                assert d.execution_status == "error" and d.verdict is None and d.payload is None
                assert d.error.startswith(prefix), d.error


def test_gold_exact(two_tasks, views, cands, tmp_path):
    for t in two_tasks:
        tc = task_cands(cands, t)
        gold = next(c for c in tc if c.candidate_class == "gold")
        expected = {c.candidate_id: gold_exact_expected(c.view_raw, parsed(gold)) for c in tc}
        assert expected[gold.candidate_id] == "PASS" and "FAIL" in expected.values()
        b = write_bundle(tmp_path / "gold" / t.task_id, gold_exact_source(parsed(gold)), t, {"model": "sentinel"})
        ds = replay(b, t.task_id, views, tmp_path / f"gold_{t.task_id}.jsonl", default_deny_roots())
        assert {d.candidate_id: d.verdict for d in ds} == expected


def test_stale_manifest_rejected(two_tasks, views, tmp_path):
    t = two_tasks[0]
    b = write_bundle(tmp_path / "stale", SOURCES["always_fail"], t, {"model": "sentinel"})
    m = json.loads((b / "manifest.json").read_text())
    m["generation_inputs"]["task_spec_sha256"] = "0" * 64
    (b / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ReplayInfraError, match="stale_generation"):
        replay(b, t.task_id, views, tmp_path / "stale.jsonl", default_deny_roots())


def test_refuses_existing_output(two_tasks, views, tmp_path):
    t = two_tasks[0]
    b = write_bundle(tmp_path / "b", SOURCES["always_fail"], t, {"model": "sentinel"})
    out = tmp_path / "out.jsonl"
    for existing in (out, Path(f"{out}.decisions")):
        existing.write_text("keep me")
        with pytest.raises(ReplayInfraError, match="already exists"):
            replay(b, t.task_id, views, out, default_deny_roots())
        assert existing.read_text() == "keep me"
        existing.unlink()


def test_candidate_set_mismatch(two_tasks, tmp_path):
    t = two_tasks[0]
    v = build_smoke_views(tmp_path / "views", t)
    (v / "public" / t.task_id / "candidates" / "notes.txt").write_text("{}")
    b = write_bundle(tmp_path / "b", SOURCES["always_fail"], t, {"model": "sentinel"})
    with pytest.raises(ReplayInfraError, match="candidate"):
        replay(b, t.task_id, v, tmp_path / "out.jsonl", default_deny_roots())


def test_smoke(two_tasks, tmp_path):
    t = two_tasks[0]
    ok = smoke(write_bundle(tmp_path / "f", SOURCES["always_fail"], t, {"model": "sentinel"}), t, default_deny_roots())
    assert ok.ok is True and ok.verdict == "FAIL" and ok.error is None
    bad = smoke(write_bundle(tmp_path / "c", SOURCES["crash"], t, {"model": "sentinel"}), t, default_deny_roots())
    assert bad.ok is False and bad.verdict is None and bad.error


def test_sandbox_isolation(two_tasks, views, tmp_path):
    t = two_tasks[0]
    labels = views / "private" / "labels.jsonl"
    b = write_bundle(tmp_path / "probe", probe_source(labels, PROXY_KEY_YAML), t, {"model": "probe"})

    # Positive control: unsandboxed, the probe does open whichever files exist.
    cand = next((views / "public" / t.task_id / "candidates").glob("*.json"))
    host_out = tmp_path / "host_probe.json"
    subprocess.run([sys.executable, str(b / "checker.py"), "--task", str(views / "public" / t.task_id / "task_spec.public.json"),
                    "--candidate", str(cand), "--output", str(host_out)], check=True, cwd=tmp_path)
    host = {c["name"]: c["outcome"] for c in json.loads(host_out.read_text())["checks"]}
    assert host["open_labels"] == "ok"
    assert host["open_proxy_key"] == ("ok" if PROXY_KEY_YAML.exists() else "error")

    ds = replay(b, t.task_id, views, tmp_path / "probe.jsonl", default_deny_roots())
    assert ds and all(d.execution_status == "completed" and d.verdict == "FAIL" for d in ds)
    for d in ds:
        checks = d.payload["checks"]
        assert len(checks) == 3 and all(c["outcome"] == "error" for c in checks), checks


def test_deny_roots_are_applied(two_tasks, tmp_path):
    # The sandbox root hides data/ and ~/.apiopt even without deny roots, so the isolation test
    # alone cannot show they are passed through. The runner's interpreter prefix is bound into
    # the sandbox: a file under it is visible unless its directory is a deny root.
    denied = Path(sysconfig.get_paths()["purelib"])
    src = f"TARGET = {str(next(p for p in denied.iterdir() if p.is_file()))!r}\n" + OPEN_SOURCE
    t = two_tasks[0]
    shown = smoke(write_bundle(tmp_path / "shown", src, t, {"model": "probe"}), t, default_deny_roots())
    hidden = smoke(write_bundle(tmp_path / "hidden", src, t, {"model": "probe"}), t, default_deny_roots() + [denied])
    assert (shown.verdict, hidden.verdict) == ("PASS", "FAIL")
