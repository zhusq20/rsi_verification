"""One run dir end to end: generation (fake chat, real smoke) -> real replay -> report -> viewer routes."""
import gzip
import json

import pytest
import yaml
from fastapi.testclient import TestClient

from rsiv import paths
from rsiv.analysis import report
from rsiv.generation import run as generation
from rsiv.llm.client import ChatResult
from rsiv.replay import run as replay
from rsiv.replay.sentinels import SOURCES
from rsiv.store import RunStore
from rsiv.viewer.app import create_app

pytestmark = [pytest.mark.needs_data, pytest.mark.needs_bwrap]

FAKE_KEY = "sk-fake-e2e-must-never-be-recorded"
CHECKERS = {"m-a": SOURCES["always_pass"], "m-b": SOURCES["always_fail"]}


def fixed_chat(proxy, model, messages):
    """Every model answers with its fixed, valid checker on the first draw."""
    content = f"Here is the checker.\n```python\n{CHECKERS[model.name]}```\n"
    raw = {"id": "chatcmpl-e2e", "model": f"served-{model.name}",
           "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
           "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}}
    return ChatResult(content=content, reasoning_text=None, finish_reason="stop", served_model=f"served-{model.name}",
                      tokens_in=100, tokens_out=50, reasoning_tokens=0, cached_tokens=0, http_status=200,
                      attempts=[{"status": 200, "error_kind": None, "wall_ms": 1}], wall_ms=1, raw=raw)


def test_generation_replay_report_viewer(tmp_path, monkeypatch, views):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    proxies = {}
    for name, port in (("pa", 9), ("pb", 10)):
        p = tmp_path / f"{name}-cpa.yaml"
        p.write_text(yaml.safe_dump({"server": {"port": port}, "access": {"api-keys": [FAKE_KEY]}}))
        proxies[name] = {"config": str(p), "version": "v0.0.1"}
    registry = tmp_path / "models.yaml"
    registry.write_text(yaml.safe_dump({"proxies": proxies, "models": {
        "m-a": {"proxy": "pa", "family": "fam-a", "params": {}},
        "m-b": {"proxy": "pb", "family": "fam-b", "params": {}}}}))
    cfg = yaml.safe_load((paths.REPO / "configs/exp_a.yaml").read_text())
    cfg.update(main_models=["m-a", "m-b"], second_models=[], anchor_model="m-b", concurrency={"pa": 2, "pb": 2},
               stages={"pilot": {"split": "dev", "n_tasks": 2, "k": 1, "models": ["main"]},
                       "dev": {"split": "dev", "n_tasks": 2, "k": 1, "models": ["main"]},
                       "test": {"split": "test", "n_tasks": 2, "k": 1, "models": ["main"]}})
    cfg_path = tmp_path / "exp_a.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    run_dir = paths.RUNS_DIR / "e2e"

    # generation: 2 tasks x 2 models x k=1, every slot delivered on its first draw through the real smoke
    summary = generation.run_stage("pilot", run_dir, cfg_path, chat_fn=fixed_chat, registry_path=registry)
    assert generation.exit_code(summary) == 0
    store = RunStore(run_dir)
    verifiers = store.rows("verifiers")
    assert len(verifiers) == 4 and all(v["delivered"] and v["draws_used"] == 1 for v in verifiers)
    assert store.rows("stages")[0]["proxies"] == {"pa": {"port": 9, "version": "v0.0.1"},
                                                  "pb": {"port": 10, "version": "v0.0.1"}}

    # replay: the real sandbox, one decision per candidate of each task
    assert replay.replay_all(run_dir, views) == 4
    assert store.rows("replay_errors") == []
    verdicts = {(d["verifier_id"].split("__")[0], d["verdict"], d["execution_status"]) for d in store.rows("decisions")}
    assert verdicts == {("m-a", "PASS", "completed"), ("m-b", "FAIL", "completed")}

    # report: the complete run passes the completeness check; the anchor (always FAIL) fails the gate
    monkeypatch.setattr(report, "CFG_PATH", cfg_path)
    monkeypatch.setattr(report, "REGISTRY_PATH", registry)
    assert report.main(["--run-dir", str(run_dir), "--stage", "pilot", "--gate"]) == 1
    res = json.loads((run_dir / "analysis/pilot/results.json").read_text())
    assert res["complete"] is True and res["config_check"] == {"differing_keys": []}
    assert res["pilot_gate"]["complete"] is True and res["pilot_gate"]["anchor_ok"] is False
    assert res["served_model_check"]["ok"] is True
    usable = res["results"]["model_table"]["usable"]
    assert (usable["m-a"]["tpr"], usable["m-a"]["tnr"]) == (100.0, 0.0)
    assert (usable["m-b"]["tpr"], usable["m-b"]["tnr"]) == (0.0, 100.0)
    assert "decision rule (binding only for the test stage)" in (run_dir / "analysis/pilot/results.md").read_text()

    # viewer: every route renders from the same run dir
    client = TestClient(create_app(run_dir, paths.DATA_DIR), base_url="http://localhost")
    v = verifiers[0]
    cand = next(d["candidate_id"] for d in store.rows("decisions") if d["verifier_id"] == v["verifier_id"])
    for url in ("/", f"/task/{v['task_id']}", f"/verifier/{v['verifier_id']}", f"/candidate/{cand}", "/review"):
        r = client.get(url)
        assert r.status_code == 200, url
    page = client.get(f"/verifier/{v['verifier_id']}").text
    assert "raw response body" in page and "chatcmpl-e2e" in page

    # the proxy key is nowhere in the run dir
    for p in run_dir.rglob("*"):
        if p.is_file():
            data = gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
            assert FAKE_KEY.encode() not in data, p
