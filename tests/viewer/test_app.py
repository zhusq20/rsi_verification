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
    return TestClient(create_app(mini_run.run_dir, mini_run.data_dir))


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


def test_no_review_yet(tmp_path):
    run = tmp_path / "run"
    RunStore(run).init({})
    assert "no label review yet" in TestClient(create_app(run, tmp_path / "nodata")).get("/review").text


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
    c = TestClient(create_app(run, tmp_path / "nodata"))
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
    t = TestClient(create_app(mini_run.run_dir, mini_run.data_dir)).get(f"/verifier/{mini_run.delivered_id}").text
    assert "SECRET-OUTSIDE" not in t and "(not shown)" in t


def test_reload_and_stale_analysis(mini_run):
    res = mini_run.run_dir / "analysis" / "pilot" / "results.json"
    res.parent.mkdir(parents=True)
    res.write_text(json.dumps({"complete": False, "missing_slots": ["a__b__s0"], "results": {"primary": {
        "delta": 0.25, "ci95": [0.1, 0.4], "decision": None, "decision_note": "undefined-note"}}}))
    old = (mini_run.run_dir / "decisions.jsonl").stat().st_mtime - 100
    os.utime(res, (old, old))
    c = TestClient(create_app(mini_run.run_dir, mini_run.data_dir))
    t = c.get("/").text
    assert "stale" in t and "undefined-note" in t and "a__b__s0" in t and "0.25" in t
    (mini_run.run_dir / "analysis" / "pilot" / "results.json").write_text("{not json")
    r = c.post("/reload", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/"
    assert c.get("/").status_code == 200


def test_binds_localhost():
    a = serve_args([])
    assert a.host == "127.0.0.1" and a.port == 8765
    with pytest.raises(SystemExit):
        serve_args(["--host", "0.0.0.0"])
