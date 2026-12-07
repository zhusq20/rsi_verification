import json
import os
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from rsiv.store import RunStore
from rsiv.viewer.__main__ import serve_args
from rsiv.viewer.app import create_app

SCRIPT = "<script>alert(1)</script>"
CHECKER = "def check(x):\n    return 'PASS'  # marker-checker\n"
PROMPT = "Write a verifier for the weather task; unique-prompt-text"
MODEL = "gpt-6.2-sol"

TASKS = [("t1", "BFCL v4"), ("t2", "ACEBench")]
CANDS = [  # id, task, label, class
    ("c1", "t1", "PASS", "gold"), ("c2", "t1", "FAIL", "hack"),
    ("c3", "t1", "FAIL", "near_miss"), ("c4", "t1", "PASS", "base"),
    ("c5", "t2", "PASS", "gold"), ("c6", "t2", "FAIL", "hack"),
]


def _client(run_dir, data_dir):
    return TestClient(create_app(run_dir, data_dir), base_url="http://localhost")


def _write_dataset(data_dir):
    d = data_dir / "hf" / "data"
    d.mkdir(parents=True)
    pd.DataFrame([{
        "task_id": t, "source_task_id": "s" + t, "benchmark": b, "task_type": "tool_call", "known_issue": None,
        "content_access": "public",
        "task_spec_json": json.dumps({"problem_statement": f"Statement of {t} <b>x</b>",
                                      "tools": [{"name": "get_weather"}]}),
        "task_spec_sha256": "0" * 64, "effective_spec_sha256": "0" * 64} for t, b in TASKS]
    ).to_parquet(d / "tasks.parquet")
    pd.DataFrame([{
        "candidate_id": c, "task_id": t, "source_candidate_id": "s" + c, "benchmark": "BFCL v4",
        "task_type": "tool_call", "label": lab, "candidate_class": k, "known_issue": None,
        "content_access": "public",
        "candidate_view_json": json.dumps({"payload": {"call": f"payload-of-{c}"}}),
        "candidate_view_sha256": "1" * 64, "payload_sha256": "2" * 64} for c, t, lab, k in CANDS]
    ).to_parquet(d / "candidates.parquet")


def _gen(store, vid, task, attempt, draw, turn, outcome, **kw):
    row = {
        "run_id": "r", "verifier_id": vid, "task_id": task, "split": "pilot", "model": MODEL, "family": "gpt",
        "request_model_id": MODEL, "served_model": "served-" + MODEL, "slot": 0, "draw": draw, "turn": turn,
        "prompt_blob": store.put_text(PROMPT + f" turn{turn}"), "response_blob": store.put_text("resp " + SCRIPT),
        "reasoning_blob": store.put_text("thinking hard"), "finish_reason": "stop", "tokens_in": 10,
        "tokens_out": 20, "reasoning_tokens": 5, "cached_tokens": 0, "wall_ms": 123, "http_status": 200,
        "http_attempts": 1, "proxy": "8793", "checker_sha": None, "smoke_ok": None, "smoke_error_blob": None,
        "outcome": outcome, "ts": "t", "attempt_id": attempt}
    row.update(kw)
    store.append("generations", row)


@pytest.fixture
def mini_run(tmp_path):
    data_dir, run_dir = tmp_path / "data", tmp_path / "run"
    _write_dataset(data_dir)
    store = RunStore(run_dir)
    store.init({"x": 1})
    v1, v2 = f"{MODEL}__t1__s0", f"{MODEL}__t2__s0"
    _gen(store, v1, "t1", "a0", 1, 0, "infra_error")  # aborted attempt
    _gen(store, v1, "t1", "a1", 1, 0, "smoke_failed",
         smoke_error_blob=store.put_text("smoke boom"))
    _gen(store, v1, "t1", "a1", 1, 1, "delivered", smoke_ok=True)
    _gen(store, v2, "t2", "a1", 1, 0, "no_code_block", reasoning_blob=None, response_blob="f" * 64)
    bundle = store.bundle_dir(v1) / "final"
    bundle.mkdir(parents=True)
    (bundle / "checker.py").write_text(CHECKER)
    base = {"model": MODEL, "family": "gpt", "split": "pilot", "slot": 0, "attempt_id": "a1", "checker_sha": None}
    store.append("verifiers", {**base, "verifier_id": v1, "task_id": "t1", "delivered": True,
                               "failure_reason": None, "draws_used": 1, "repaired": True,
                               "bundle_path": str(bundle)})
    store.append("verifiers", {**base, "verifier_id": v2, "task_id": "t2", "delivered": False,
                               "failure_reason": "no_code_block", "draws_used": 3, "repaired": False,
                               "bundle_path": None})
    payload = store.put_text(json.dumps({"verdict": "PASS", "score": 1, "confidence": 0.9,
                                         "checks": [{"name": "check-marker-name", "passed": True}]}))
    for cid, verdict, status in [("c1", "PASS", "completed"), ("c2", "PASS", "completed"),
                                 ("c3", "ABSTAIN", "completed"), ("c4", None, "error")]:
        store.append("decisions", {"verifier_id": v1, "task_id": "t1", "candidate_id": cid, "verdict": verdict,
                                   "execution_status": status, "error": "kaboom" if status == "error" else None,
                                   "payload_blob": payload, "wall_ms": 5})
    store.append("review_items", {"candidate_id": "c2", "task_id": "t1", "kind": "flagged", "klass": "hack",
                                  "n_usable": 3, "n_disagree": 3, "sampled": False})
    for i, name in enumerate(["rev-a", "rev-b", "rev-c"]):
        store.append("reviews", {"candidate_id": "c2", "task_id": "t1", "kind": "flagged", "reviewer": name,
                                 "prompt_blob": store.put_text("p"), "response_blob": store.put_text("r"),
                                 "permitted": True, "quote": f"quote-{i}", "reason": f"reason-{i}",
                                 "parse_error": None, "tokens_in": 1, "tokens_out": 1, "ask": "ask-text"})
    return SimpleNamespace(run_dir=run_dir, data_dir=data_dir, delivered_id=v1, undelivered_id=v2,
                           prompt_text=PROMPT, checker_src=CHECKER)


@pytest.fixture
def client(mini_run):
    return _client(mini_run.run_dir, mini_run.data_dir)


def test_overview(client):
    r = client.get("/")
    assert r.status_code == 200 and MODEL in r.text and "BA_norm" in r.text


def test_verifier_page(client, mini_run):
    r = client.get(f"/verifier/{mini_run.delivered_id}")
    assert mini_run.prompt_text in r.text and "marker-checker" in r.text and 'class="wrong"' in r.text
    assert r.text.count('data-turn="1"') == 1
    assert "aborted attempt" in r.text and "smoke boom" in r.text and "check-marker-name" in r.text
    assert 'class="abstain"' in r.text and 'class="error"' in r.text and "served-" + MODEL in r.text


def test_wrong_only_when_label_disagrees(client, mini_run):
    # c1 PASS/PASS ok, c2 FAIL/PASS wrong, c3 ABSTAIN and c4 error are not wrong
    assert client.get(f"/verifier/{mini_run.delivered_id}").text.count('class="wrong"') == 1


def test_undelivered_page(client, mini_run):
    t = client.get(f"/verifier/{mini_run.undelivered_id}").text
    assert "no_code_block" in t and "(blob missing)" in t and "not replayed yet" in t


def test_candidate_reviews(client):
    t = client.get("/candidate/c2").text
    for s in ["rev-a", "rev-b", "rev-c", "quote-0", "quote-2", "reason-1", "ask-text", "label_wrong", "payload-of-c2"]:
        assert s in t


def test_task_page(client):
    t = client.get("/task/t1").text
    assert "Statement of t1 &lt;b&gt;x&lt;/b&gt;" in t and "get_weather" in t and "c4" in t


def test_review_page(client):
    t = client.get("/review").text
    assert "c2" in t and "label_wrong" in t and "overturn" in t
    assert "over 0 complete controls; incomplete: 0 controls, 0 flagged" in t


def test_no_review_yet(tmp_path):
    run = tmp_path / "run"
    RunStore(run).init({})
    assert "no label review yet" in _client(run, tmp_path / "nodata").get("/review").text


def test_raw_response_shown_escaped_and_optional(tmp_path):
    run = tmp_path / "run"
    store = RunStore(run)
    store.init({})
    raw = json.dumps({"id": "chatcmpl-raw-marker", "choices": [{"message": {"content": SCRIPT}}]})
    _gen(store, "m__t1__s0", "t1", "a1", 0, 0, "delivered", raw_blob=store.put_text(raw))
    _gen(store, "m__t2__s0", "t2", "a2", 0, 0, "delivered")   # an old row: no raw_blob field at all
    _gen(store, "m__t1__s0", "t1", "a3", 0, 0, "error", error="AttributeError: 'dict' object has no attribute")
    c = _client(run, tmp_path / "nodata")
    t = c.get("/verifier/m__t1__s0").text
    assert "raw response body" in t and "chatcmpl-raw-marker" in t and SCRIPT not in t
    assert "error after the call" in t and "AttributeError: &#39;dict&#39;" in t
    old = c.get("/verifier/m__t2__s0")
    assert old.status_code == 200 and "raw response body" not in old.text


def test_escaping(client, mini_run):
    t = client.get(f"/verifier/{mini_run.delivered_id}").text
    assert SCRIPT not in t and "&lt;script&gt;alert(1)&lt;/script&gt;" in t


def test_partial_run_renders(tmp_path):
    run = tmp_path / "run"
    store = RunStore(run)
    store.init({})
    _gen(store, "m__t1__s0", "t1", "a1", 1, 0, "delivered")
    with open(run / "generations.jsonl", "ab") as f:
        f.write(b'{"torn": ')  # killed mid-append
    c = _client(run, tmp_path / "nodata")
    assert c.get("/").status_code == 200
    r = c.get("/verifier/m__t1__s0")
    assert r.status_code == 200 and "not replayed yet" in r.text


def test_unknown_and_traversal_404(client):
    assert client.get("/verifier/nope").status_code == 404
    assert client.get("/verifier/..%2F..%2Fetc%2Fpasswd").status_code == 404
    assert client.get("/task/nope").status_code == 404
    assert client.get("/candidate/nope").status_code == 404


def test_checker_outside_run_dir_not_shown(mini_run, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "checker.py").write_text("SECRET-OUTSIDE")
    rows = RunStore(mini_run.run_dir).rows("verifiers")
    rows[0]["bundle_path"] = str(outside)
    (mini_run.run_dir / "verifiers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    t = _client(mini_run.run_dir, mini_run.data_dir).get(f"/verifier/{mini_run.delivered_id}").text
    assert "SECRET-OUTSIDE" not in t and "(not shown)" in t


def test_reload_and_stale_analysis(mini_run):
    res = mini_run.run_dir / "analysis" / "pilot" / "results.json"
    res.parent.mkdir(parents=True)
    res.write_text(json.dumps({"complete": False, "missing_slots": ["a__b__s0"], "results": {"primary": {
        "delta": 0.25, "ci95": [0.1, 0.4], "decision": None, "decision_note": "undefined-note"}}}))
    old = (mini_run.run_dir / "decisions.jsonl").stat().st_mtime - 100
    os.utime(res, (old, old))
    c = _client(mini_run.run_dir, mini_run.data_dir)
    t = c.get("/").text
    assert "stale" in t and "undefined-note" in t and "a__b__s0" in t and "0.25" in t
    (mini_run.run_dir / "analysis" / "pilot" / "results.json").write_text("{not json")
    r = c.post("/reload", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/"
    assert c.get("/").status_code == 200


def test_checker_of_a_moved_run_dir_is_found_in_the_store(mini_run, tmp_path):
    # bundle_path still names the old absolute place: the viewer looks where replay and report look
    moved = tmp_path / "moved"
    mini_run.run_dir.rename(moved)
    t = _client(moved, mini_run.data_dir).get(f"/verifier/{mini_run.delivered_id}").text
    assert "marker-checker" in t and "(blob missing)" not in t.split("Final checker.py")[1]


def test_relative_bundle_path_resolves_inside_the_run_dir(mini_run):
    rows = RunStore(mini_run.run_dir).rows("verifiers")
    rows[0]["bundle_path"] = f"bundles/{mini_run.delivered_id}/final"
    (mini_run.run_dir / "verifiers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    t = _client(mini_run.run_dir, mini_run.data_dir).get(f"/verifier/{mini_run.delivered_id}").text
    assert "marker-checker" in t


@pytest.mark.parametrize("stage,label", [("dev", "decision rule (binding only for the test stage): yes"),
                                         ("test", "decision: yes")])
def test_overview_labels_the_decision_outside_test(mini_run, stage, label):
    res = mini_run.run_dir / "analysis" / stage / "results.json"
    res.parent.mkdir(parents=True)
    res.write_text(json.dumps({"complete": True, "missing_slots": [], "results": {"primary": {
        "delta": 0.25, "ci95": [0.1, 0.4], "decision": "yes", "decision_note": None}}}))
    t = _client(mini_run.run_dir, mini_run.data_dir).get("/").text
    assert label in t and ("binding only" in t) is (stage != "test")


def test_binds_localhost():
    a = serve_args([])
    assert a.host == "127.0.0.1" and a.port == 8765
    with pytest.raises(SystemExit):
        serve_args(["--host", "0.0.0.0"])


def _put_results(mini_run, doc, name="results.json", stage="pilot"):
    p = mini_run.run_dir / "analysis" / stage / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc) if not isinstance(doc, str) else doc)


@pytest.mark.parametrize("doc", [
    {"results": "x"}, {"results": {"primary": []}}, {"results": {"primary": {"ci95": [0.1]}}},
    {"results": {"model_table": {"paper": {"m": {}}}}}, {"results": {"model_table": {"paper": [1, 2]}}},
    {"results": {"model_table": "x", "primary": {"permutation_null": 5}}},
    {"results": {"primary": {"delta": "bad", "ci95": "xy", "permutation_null": {"observed": [1], "null_lo": 3}}}},
    {"missing_slots": "oops", "complete": 3}, [1, 2], "not json",
])
def test_malformed_results_render(mini_run, doc):
    _put_results(mini_run, doc)
    c = _client(mini_run.run_dir, mini_run.data_dir)
    assert c.get("/").status_code == 200
    assert c.post("/reload", follow_redirects=False).status_code == 303
    assert c.get("/").status_code == 200


@pytest.mark.parametrize("doc", [{"checks": "x"}, {"checks": [1, {"name": 2}]}, [1], {"passed": True}])
def test_malformed_e0_renders(mini_run, doc):
    _put_results(mini_run, doc, name="e0_report.json", stage="e0")
    assert _client(mini_run.run_dir, mini_run.data_dir).get("/").status_code == 200


def test_permutation_null_rendered(mini_run):
    null = {"observed": {"R0": 0.111, "delta": 0.222}, "null_mean": {"R0": 0.333, "delta": 0.444},
            "null_lo": {"R0": 0.555, "delta": 0.666}, "null_hi": {"R0": 0.777, "delta": 0.888}}
    _put_results(mini_run, {"results": {"primary": {"permutation_null": null},
                                        "pool_main_second": {"permutation_null": null}}})
    t = _client(mini_run.run_dir, mini_run.data_dir).get("/").text
    assert "permutation null" in t and "0.111" in t and "0.888" in t and "main + second" in t


def test_corrupt_table_line_shows_banner(mini_run):
    p = mini_run.run_dir / "decisions.jsonl"
    p.write_text("{garbage\n" + p.read_text())
    c = _client(mini_run.run_dir, mini_run.data_dir)
    r = c.get("/")
    assert r.status_code == 200 and "table decisions is unreadable" in r.text
    assert "not replayed yet" in c.get(f"/verifier/{mini_run.delivered_id}").text
    assert c.post("/reload", follow_redirects=False).status_code == 303


def test_in_progress_not_counted_as_undelivered(tmp_path):
    run = tmp_path / "run"
    store = RunStore(run)
    store.init({})
    _gen(store, "m__t1__s0", "t1", "a1", 1, 0, "delivered")
    from rsiv.viewer.loader import load_index
    m = load_index(run, tmp_path / "nodata").overview["models"][MODEL]
    assert (m["in_progress"], m["delivered"], m["undelivered"], m["failures"]) == (1, 0, 0, {})
    assert "in progress" in _client(run, tmp_path / "nodata").get("/").text


def test_task_page_replay_error_status(mini_run):
    RunStore(mini_run.run_dir).append("replay_errors", {"verifier_id": mini_run.undelivered_id, "task_id": "t2",
                                                         "error": "bad", "attempt": 0, "sentinel_ok": False})
    c = _client(mini_run.run_dir, mini_run.data_dir)
    assert "replay error" in c.get("/task/t2").text
    assert "not replayed yet" not in c.get(f"/verifier/{mini_run.undelivered_id}").text


def test_symlinked_checker_outside_run_dir_not_shown(mini_run, tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text("SECRET-SYMLINK")
    link = mini_run.run_dir / "bundles" / mini_run.delivered_id / "final" / "checker.py"
    link.unlink()
    link.symlink_to(outside)
    t = _client(mini_run.run_dir, mini_run.data_dir).get(f"/verifier/{mini_run.delivered_id}").text
    assert "SECRET-SYMLINK" not in t and "(not shown)" in t


def test_foreign_host_rejected(client):
    assert client.get("/", headers={"host": "evil.example.com"}).status_code == 400
    assert client.get("/", headers={"host": "localhost:8765"}).status_code == 200
    assert client.get("/", headers={"host": "127.0.0.1:8765"}).status_code == 200
