"""Generation orchestrator. Every model call and smoke run is a scripted fake; no network, no sandbox."""
import fcntl
import gzip
import hashlib
import json
import re
import threading
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from rsiv import paths
from rsiv.data.split import load_split, stage_tasks
from rsiv.data.vb_dataset import DatasetIntegrityError, Task
from rsiv.generation import run
from rsiv.generation.prompt import PROMPT_TEMPLATE_SHA, build_generation_messages, build_repair_messages
from rsiv.generation.run import BadRequest, InfraPause, StopModel, generate_slot
from rsiv.llm.client import ChatError, ChatResult
from rsiv.llm.registry import ModelSpec
from rsiv.replay import bridge
from rsiv.replay.bridge import ReplayInfraError, SmokeResult
from rsiv.replay.sentinels import SOURCES
from rsiv.store import ConfigMismatch, RunStore

CODE = "import json\nprint('v1')\n"
CODE2 = "import json\nprint('v2')\n"
FAKE_KEY = "sk-fake-must-never-be-recorded"
SPEC = b'{"problem_statement": "Call ping() once.", "tools": [{"name": "ping"}]}'
TASK = Task("t-1", "src-1", "BFCL v4", "tool_call", SPEC, hashlib.sha256(SPEC).hexdigest())
MODEL = ModelSpec("m-a1", "req-a1", "fam-a", "pa", {"reasoning_effort": "high"})
VID = "m-a1__t-1__s0"
DENY = [Path("/deny-root")]
PASSED = SmokeResult(True, "FAIL", None)

GENERATION_FIELDS = [
    "run_id", "verifier_id", "task_id", "split", "model", "family", "request_model_id", "served_model",
    "slot", "draw", "turn", "prompt_blob", "response_blob", "reasoning_blob", "raw_blob", "finish_reason", "tokens_in",
    "tokens_out", "reasoning_tokens", "cached_tokens", "wall_ms", "http_status", "http_attempts", "proxy",
    "checker_sha", "smoke_ok", "smoke_error_blob", "outcome", "error", "ts", "attempt_id"]
VERIFIER_FIELDS = [
    "verifier_id", "model", "family", "task_id", "split", "slot", "delivered", "failure_reason",
    "draws_used", "repaired", "bundle_path", "checker_sha", "attempt_id"]


def block(code=CODE):
    return f"Here is the checker.\n```python\n{code}```\n"


def raw_body(content, finish="stop"):
    return {"id": "chatcmpl-fake", "created": 1765000000, "model": "served-x",
            "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}}


def reply(content=None, finish="stop"):
    content = block() if content is None else content
    return ChatResult(content=content, reasoning_text="thinking...",
                      finish_reason=finish, served_model="served-x", tokens_in=100, tokens_out=50,
                      reasoning_tokens=20, cached_tokens=0, http_status=200,
                      attempts=[{"status": 200, "error_kind": None, "wall_ms": 7}], wall_ms=7,
                      raw=raw_body(content, finish))


def failed(error="NONZERO_EXIT: Traceback (most recent call last): KeyError: 'calls'"):
    return SmokeResult(False, None, error)


class Chat:
    """chat_fn fake. Per model name, a script of replies or exceptions; its last entry repeats."""

    def __init__(self, scripts=None, delay=0.0, delays=None):
        self.scripts = {k: list(v) for k, v in (scripts or {}).items()}
        self.delay = delay
        self.delays = delays or {}  # per model name, overrides delay
        self.calls = []    # (model name, messages)
        self.proxies = []  # (model.proxy, proxy passed in)
        self.inflight = defaultdict(int)
        self.peak = defaultdict(int)
        self.lock = threading.Lock()

    def __call__(self, proxy, model, messages):
        with self.lock:
            self.calls.append((model.name, messages))
            self.proxies.append((model.proxy, proxy))
            self.inflight[model.proxy] += 1
            self.peak[model.proxy] = max(self.peak[model.proxy], self.inflight[model.proxy])
            script = self.scripts.setdefault(model.name, [reply()])
            step = script.pop(0) if len(script) > 1 else script[0]
        time.sleep(self.delays.get(model.name, self.delay))
        with self.lock:
            self.inflight[model.proxy] -= 1
        if isinstance(step, Exception):
            raise step
        return step

    def count(self, name):
        return sum(n == name for n, _ in self.calls)


class Smoke:
    """smoke_fn fake: a script of SmokeResults or exceptions; its last entry repeats."""

    def __init__(self, *script):
        self.script = list(script) or [PASSED]
        self.calls = []  # (bundle, deny_roots)
        self.seen = []   # (task_id, checker source)
        self.lock = threading.Lock()

    def __call__(self, bundle, task, deny_roots):
        with self.lock:
            self.calls.append((Path(bundle), list(deny_roots)))
            self.seen.append((task.task_id, (Path(bundle) / "checker.py").read_text()))
            step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(step, Exception):
            raise step
        return step


@pytest.fixture
def store(tmp_path):
    return RunStore(tmp_path / "run-x")


def gen(store, chat, smoke, **kw):
    return generate_slot(MODEL, TASK, "dev", 0, store, chat, smoke, deny_roots=DENY, **kw)


def outcomes(store):
    return [(g["draw"], g["turn"], g["outcome"]) for g in store.rows("generations")]


# ---------------------------------------------------------------- generate_slot


def test_first_draw_delivered(store):
    chat, smoke = Chat(), Smoke()
    row = gen(store, chat, smoke)
    root = store.bundle_dir(VID)
    sha = hashlib.sha256(CODE.encode()).hexdigest()
    assert store.rows("verifiers") == [row]
    assert list(row) == VERIFIER_FIELDS
    assert re.fullmatch(r"[0-9a-f]{32}", row["attempt_id"])
    assert row == {"verifier_id": VID, "model": "m-a1", "family": "fam-a", "task_id": "t-1", "split": "dev",
                   "slot": 0, "delivered": True, "failure_reason": None, "draws_used": 1, "repaired": False,
                   "bundle_path": str(root / "final"), "checker_sha": sha, "attempt_id": row["attempt_id"]}
    assert (root / "final" / "checker.py").read_text() == CODE and store.get_text(sha) == CODE
    assert json.loads((root / "final" / "manifest.json").read_text())["harness"] == {
        "model": "m-a1", "request_id": "req-a1", "family": "fam-a", "slot": 0, "draw": 0, "turn": 0}
    assert smoke.calls == [(root / "draw0", DENY)]

    [g] = store.rows("generations")
    assert list(g) == GENERATION_FIELDS
    assert {k: v for k, v in g.items() if not k.endswith("_blob") and k != "ts"} == {
        "run_id": "run-x", "verifier_id": VID, "task_id": "t-1", "split": "dev", "model": "m-a1",
        "family": "fam-a", "request_model_id": "req-a1", "served_model": "served-x", "slot": 0, "draw": 0,
        "turn": 0, "finish_reason": "stop", "tokens_in": 100, "tokens_out": 50, "reasoning_tokens": 20,
        "cached_tokens": 0, "wall_ms": 7, "http_status": 200,
        "http_attempts": [{"status": 200, "error_kind": None, "wall_ms": 7}], "proxy": "pa",
        "checker_sha": sha, "smoke_ok": True, "outcome": "delivered", "error": None,
        "attempt_id": row["attempt_id"]}
    assert json.loads(store.get_text(g["prompt_blob"])) == build_generation_messages(TASK) == chat.calls[0][1]
    assert store.get_text(g["response_blob"]) == block()
    assert store.get_text(g["reasoning_blob"]) == "thinking..."
    assert json.loads(store.get_text(g["raw_blob"])) == raw_body(block())
    assert g["smoke_error_blob"] is None


def test_raw_body_is_kept_when_a_later_step_crashes(store):
    # A bug after the paid call (here in the smoke step) must not lose the response body.
    with pytest.raises(RuntimeError, match="smoke bug"):
        gen(store, Chat(), Smoke(RuntimeError("smoke bug")))
    sha = hashlib.sha256(json.dumps(raw_body(block()), ensure_ascii=False).encode()).hexdigest()
    assert json.loads(store.get_text(sha))["id"] == "chatcmpl-fake"


def test_old_style_reply_without_raw_body(store):
    r = reply()
    r.raw = None
    row = gen(store, Chat({"m-a1": [r]}), Smoke())
    assert row["delivered"] and store.rows("generations")[0]["raw_blob"] is None


def test_repair_success(store):
    err = "NONZERO_EXIT: KeyError: 'calls'"
    chat, smoke = Chat({"m-a1": [reply(), reply(block(CODE2))]}), Smoke(failed(err), PASSED)
    row = gen(store, chat, smoke)
    root = store.bundle_dir(VID)
    assert (row["delivered"], row["repaired"], row["draws_used"]) == (True, True, 1)
    assert outcomes(store) == [(0, 0, "repair_needed"), (0, 1, "delivered")]
    g0, g1 = store.rows("generations")
    assert (g0["smoke_ok"], store.get_text(g0["smoke_error_blob"])) == (False, err)
    assert chat.calls[1][1] == build_repair_messages(build_generation_messages(TASK), block(), err)
    assert json.loads(store.get_text(g1["prompt_blob"])) == chat.calls[1][1]
    assert [b for b, _ in smoke.calls] == [root / "draw0", root / "draw0r"]
    assert row["checker_sha"] == g1["checker_sha"] == hashlib.sha256(CODE2.encode()).hexdigest()
    assert (Path(row["bundle_path"]) / "checker.py").read_text() == CODE2
    assert json.loads((root / "final" / "manifest.json").read_text())["harness"]["turn"] == 1


def test_no_code_three_times(store):
    chat, smoke = Chat({"m-a1": [reply("I would rather not.")]}), Smoke()
    row = gen(store, chat, smoke)
    assert {k: row[k] for k in ("delivered", "failure_reason", "draws_used", "repaired", "bundle_path",
                                "checker_sha")} == {
        "delivered": False, "failure_reason": "no_code_block", "draws_used": 3, "repaired": False,
        "bundle_path": None, "checker_sha": None}
    assert outcomes(store) == [(d, 0, "no_code_block") for d in range(3)]
    assert all(g["checker_sha"] is None and g["smoke_ok"] is None for g in store.rows("generations"))
    assert smoke.calls == []
    assert [m for _, m in chat.calls] == [build_generation_messages(TASK)] * 3  # fresh context per draw


def test_max_redraws_bounds_draws(store):
    row = gen(store, Chat({"m-a1": [reply("no")]}), Smoke(), max_redraws=0)
    assert (row["delivered"], row["draws_used"]) == (False, 1)
    assert len(store.rows("generations")) == 1


def test_truncated_is_redrawn(store):
    # The truncated reply holds a complete block; it must still never be extracted or run.
    chat, smoke = Chat({"m-a1": [reply(block(CODE2), finish="length"), reply()]}), Smoke()
    row = gen(store, chat, smoke)
    root = store.bundle_dir(VID)
    assert (row["delivered"], row["draws_used"], row["repaired"]) == (True, 2, False)
    assert outcomes(store) == [(0, 0, "truncated"), (1, 0, "delivered")]
    g0 = store.rows("generations")[0]
    assert (g0["finish_reason"], g0["checker_sha"], g0["smoke_ok"]) == ("length", None, None)
    assert [b for b, _ in smoke.calls] == [root / "draw1"]
    assert not (root / "draw0").exists()
    assert (root / "final" / "checker.py").read_text() == CODE


@pytest.mark.parametrize("repair", [reply(block(CODE2), finish="length"), reply("Sorry, no code.")],
                         ids=["truncated", "no-block"])
def test_failed_repair_turn_is_smoke_failed(store, repair):
    chat, smoke = Chat({"m-a1": [reply(), repair, reply()]}), Smoke(failed(), PASSED)
    row = gen(store, chat, smoke)
    root = store.bundle_dir(VID)
    assert (row["delivered"], row["draws_used"], row["repaired"]) == (True, 2, False)
    assert outcomes(store) == [(0, 0, "repair_needed"), (0, 1, "smoke_failed"), (1, 0, "delivered")]
    g1 = store.rows("generations")[1]
    assert (g1["finish_reason"], g1["checker_sha"], g1["smoke_ok"]) == (repair.finish_reason, None, None)
    assert [b for b, _ in smoke.calls] == [root / "draw0", root / "draw1"]


def test_smoke_failed_on_every_draw(store):
    row = gen(store, Chat(), Smoke(failed()))
    assert (row["delivered"], row["failure_reason"], row["draws_used"], row["bundle_path"]) == (
        False, "smoke_failed", 3, None)
    assert outcomes(store) == [(d, t, o) for d in range(3) for t, o in ((0, "repair_needed"), (1, "smoke_failed"))]
    assert sorted(p.name for p in store.bundle_dir(VID).iterdir()) == [
        "draw0", "draw0r", "draw1", "draw1r", "draw2", "draw2r"]


@pytest.mark.parametrize("kind,status,exc", [
    ("model_unavailable", 404, StopModel), ("forbidden", 403, StopModel), ("bad_request", 400, BadRequest),
    ("exhausted", 503, InfraPause)])
def test_chat_errors_leave_no_verifier_row(store, kind, status, exc):
    chat = Chat({"m-a1": [reply("no code here"), ChatError(kind, status)]})
    with pytest.raises(exc, match=kind) as raised:
        gen(store, chat, Smoke())
    if exc is StopModel:
        assert raised.value.model == "m-a1" and kind in raised.value.reason
    assert store.rows("verifiers") == []
    assert outcomes(store) == [(0, 0, "no_code_block")]  # the completed call stays on record


def test_unterminated_fence_without_length_is_truncated(store):
    # The reply was cut off but the route did not say "length": the earlier closed block is never mined.
    cut = f"Draft:\n```python\n{CODE2}```\nFinal:\n```python\nimport json\nprint('par"
    chat, smoke = Chat({"m-a1": [reply(cut), reply()]}), Smoke()
    row = gen(store, chat, smoke)
    assert outcomes(store) == [(0, 0, "truncated"), (1, 0, "delivered")]
    assert store.rows("generations")[0]["checker_sha"] is None
    assert (row["draws_used"], [src for _, src in smoke.seen]) == (2, [CODE])


def test_unexpected_error_after_the_call_is_recorded(store):
    # Non-string content from a route: the paid call is recorded (outcome "error"), the slot stays open.
    bad = reply()
    bad.content = {"parts": ["not a string"]}
    with pytest.raises(AttributeError):
        gen(store, Chat({"m-a1": [bad]}), Smoke())
    [g] = store.rows("generations")
    assert (g["outcome"], g["response_blob"]) == ("error", None) and g["error"].startswith("AttributeError")
    assert json.loads(store.get_text(g["raw_blob"]))["id"] == "chatcmpl-fake"
    assert store.rows("verifiers") == []


def test_resume_counts_completed_draws(store):
    # Draw 0 ends for a model-caused reason; draw 1 is cut off by a pause. A rerun goes on at draw 1.
    with pytest.raises(InfraPause):
        gen(store, Chat({"m-a1": [reply("no code"), ChatError("exhausted", 503)]}), Smoke())
    chat = Chat()
    row = gen(store, chat, Smoke())
    assert len(chat.calls) == 1
    assert (row["delivered"], row["draws_used"]) == (True, 2)
    assert outcomes(store) == [(0, 0, "no_code_block"), (1, 0, "delivered")]
    assert (store.bundle_dir(VID) / "draw1").is_dir() and not (store.bundle_dir(VID) / "draw0").exists()


def test_draw_cut_mid_repair_does_not_count(store):
    with pytest.raises(InfraPause):
        gen(store, Chat({"m-a1": [reply(), ChatError("exhausted", 503)]}), Smoke(failed()))
    row = gen(store, Chat(), Smoke())
    assert (row["delivered"], row["draws_used"], row["repaired"]) == (True, 1, False)
    assert outcomes(store) == [(0, 0, "repair_needed"), (0, 0, "delivered")]


def test_spent_budget_is_recorded_without_a_new_call(store, monkeypatch):
    # All three draws ended without code, then the process died before the VerifierRow was written.
    real = store.append

    def dies_on_record(table, row):
        if table == "verifiers":
            raise OSError(5, "killed before the VerifierRow")
        real(table, row)

    monkeypatch.setattr(store, "append", dies_on_record)
    with pytest.raises(OSError):
        gen(store, Chat({"m-a1": [reply("no code")]}), Smoke())
    monkeypatch.undo()
    chat = Chat()
    row = gen(store, chat, Smoke())
    assert chat.calls == []
    assert (row["delivered"], row["failure_reason"], row["draws_used"]) == (False, "no_code_block", 3)
    assert outcomes(store) == [(d, 0, "no_code_block") for d in range(3)]


def test_prior_rows_can_be_passed_in(store):
    with pytest.raises(InfraPause):
        gen(store, Chat({"m-a1": [reply("no code"), ChatError("exhausted", 503)]}), Smoke())
    prior = store.rows("generations")
    row = gen(store, Chat(), Smoke(), prior=prior + [{**prior[0], "verifier_id": "other__t-1__s0"}])
    assert row["draws_used"] == 2


def test_smoke_infra_error_pauses_then_retry_sets_orphan_aside(store):
    chat = Chat()
    with pytest.raises(InfraPause, match="bwrap"):
        gen(store, chat, Smoke(ReplayInfraError("runner exited 1: bwrap: setting up uid map")))
    assert store.rows("verifiers") == []
    [g] = store.rows("generations")
    assert (g["outcome"], g["smoke_ok"]) == ("infra_error", None)
    assert "bwrap" in store.get_text(g["smoke_error_blob"])
    root = store.bundle_dir(VID)
    assert (root / "draw0" / "checker.py").is_file()

    row = gen(store, chat, Smoke())
    [orphan] = root.parent.glob(f"{VID}.orphan-*")
    assert (orphan / "draw0" / "checker.py").read_text() == CODE
    assert row["delivered"] and row["attempt_id"] != g["attempt_id"]
    assert sorted(p.name for p in root.iterdir()) == ["draw0", "final"]
    assert [r["attempt_id"] for r in store.rows("generations")] == [g["attempt_id"], row["attempt_id"]]


@pytest.mark.needs_data
@pytest.mark.needs_bwrap
def test_real_smoke_repair_round_trip(store, two_tasks):
    # The one test that runs the real sandbox: generate_slot's bundles must satisfy the runner.
    t = two_tasks[0]
    chat = Chat({"m-a1": [reply(block(SOURCES["crash"])), reply(block(SOURCES["always_fail"]))]})
    row = generate_slot(MODEL, t, "dev", 0, store, chat, bridge.smoke)
    assert (row["delivered"], row["repaired"], row["draws_used"]) == (True, True, 1)
    assert outcomes(store) == [(0, 0, "repair_needed"), (0, 1, "delivered")]
    err = store.get_text(store.rows("generations")[0]["smoke_error_blob"])
    assert "sentinel crash" in err
    assert err in chat.calls[1][1][-1]["content"]
    assert (Path(row["bundle_path"]) / "checker.py").read_text() == SOURCES["always_fail"]


def test_recorded_slot_is_refused(store):
    row = gen(store, Chat(), Smoke())
    chat = Chat()
    with pytest.raises(ValueError, match="already"):
        gen(store, chat, Smoke())
    assert chat.calls == [] and store.rows("verifiers") == [row]
    assert (Path(row["bundle_path"]) / "checker.py").is_file()


# ---------------------------------------------------------------- run_stage


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    proxies = {}
    for name, port in (("pa", 9), ("pb", 10)):
        p = tmp_path / f"{name}-cpa.yaml"
        p.write_text(yaml.safe_dump({"server": {"port": port}, "access": {"api-keys": [FAKE_KEY]}}))
        proxies[name] = {"config": str(p)}
    proxies["pa"]["version"] = "v9.9.9"
    registry = tmp_path / "models.yaml"
    registry.write_text(yaml.safe_dump({"proxies": proxies, "models": {
        "m-a1": {"proxy": "pa", "family": "fam-a", "params": {"reasoning_effort": "high"}},
        "m-a2": {"proxy": "pa", "family": "fam-a", "params": {}},
        "m-b1": {"proxy": "pb", "family": "fam-b", "params": {}}}}))
    run_dir = tmp_path / "run-x"

    def configure(**over):
        cfg = yaml.safe_load((paths.REPO / "configs/exp_a.yaml").read_text())
        cfg.update(main_models=["m-a1", "m-b1"], second_models=["m-a2"], anchor_model="m-b1",
                   concurrency={"pa": 2, "pb": 2},
                   stages={"pilot": {"split": "dev", "n_tasks": 2, "k": 2, "models": ["main"]},
                           "test": {"split": "test", "n_tasks": 1, "k": 1, "models": ["main"]}})
        cfg.update(over)
        path = tmp_path / "exp_a.yaml"
        path.write_text(yaml.safe_dump(cfg))
        return path

    def go(stage="pilot", chat=None, smoke=None, cfg=None):
        return run.run_stage(stage, run_dir, cfg or configure(), chat_fn=chat or Chat(),
                             smoke_fn=smoke or Smoke(), registry_path=registry)

    return SimpleNamespace(configure=configure, run=go, run_dir=run_dir, store=RunStore(run_dir),
                           runs=tmp_path / "runs", registry=registry)


def pilot_task_ids(env, tasks):
    return [t.task_id for t in stage_tasks("pilot", yaml.safe_load(env.configure().read_text()), tasks, load_split())]


@pytest.mark.needs_data
def test_model_unavailable_stops_model(env):
    # m-a1 delivers one slot, then its proxy answers 404 (e.g. restarted on an old binary).
    chat = Chat({"m-a1": [reply(), ChatError("model_unavailable", 404)]})
    cfg = env.configure(concurrency={"pa": 1, "pb": 1},
                        stages={"pilot": {"split": "dev", "n_tasks": 2, "k": 3, "models": ["main"]}})
    summary = env.run(chat=chat, cfg=cfg)
    rows = env.store.rows("verifiers")
    assert all(r["delivered"] for r in rows)  # nothing recorded as a delivery failure
    assert sorted(r["model"] for r in rows) == ["m-a1"] + ["m-b1"] * 6
    assert list(summary["stopped_models"]) == ["m-a1"]
    assert "model_unavailable" in summary["stopped_models"]["m-a1"]
    assert len(summary["cancelled"]) == 5 and all(v.startswith("m-a1__") for v in summary["cancelled"])
    assert chat.count("m-a1") <= 3  # the delivery, the 404, at most one slot already in flight
    assert summary["open_slots"] == {}
    assert run.exit_code(summary) == 2


@pytest.mark.needs_data
def test_exhausted_retries_leave_slot_open(env):
    # m-b1's first call outlasts the retries: it and every other slot on proxy pb stay open.
    chat = Chat({"m-b1": [ChatError("exhausted", 503, message="after 8 tries"), reply()]})
    cfg = env.configure(concurrency={"pa": 1, "pb": 1})
    first = env.run(chat=chat, cfg=cfg)
    assert chat.count("m-b1") == 1
    assert len(first["open_slots"]) == 4 and all(v.startswith("m-b1__") for v in first["open_slots"])
    assert list(first["paused_proxies"]) == ["pb"] and "exhausted" in first["paused_proxies"]["pb"]
    assert (first["stopped_models"], first["cancelled"]) == ({}, [])
    rows = env.store.rows("verifiers")
    assert sorted(r["model"] for r in rows) == ["m-a1"] * 4 and all(r["delivered"] for r in rows)
    assert run.exit_code(first) == 3

    chat2 = Chat()
    second = env.run(chat=chat2, cfg=cfg)
    assert [name for name, _ in chat2.calls] == ["m-b1"] * 4
    assert (second["already_recorded"], second["delivered"], second["open_slots"]) == (4, 4, {})
    assert second["paused_proxies"] == {}
    assert set(first["open_slots"]) <= {r["verifier_id"] for r in env.store.rows("verifiers")}
    assert run.exit_code(second) == 0


@pytest.mark.needs_data
def test_exhausted_proxy_pauses_that_proxy_only(env):
    # Every call through pa exhausts its retries, slowly: meanwhile the other worker finishes a pb
    # slot and starts the next pa slot, which queues at pa's gate (limit 1). Once the first call
    # fails, that queued call is never sent, no further pa slot starts, and pb carries on.
    chat = Chat({"m-a1": [ChatError("exhausted", 503, message="after 8 tries")]}, delays={"m-a1": 0.5})
    cfg = env.configure(concurrency={"pa": 1, "pb": 1},
                        stages={"pilot": {"split": "dev", "n_tasks": 2, "k": 3, "models": ["main"]}})
    summary = env.run(chat=chat, cfg=cfg)
    assert chat.count("m-a1") == 1
    reasons = list(summary["open_slots"].values())
    assert sum(r.startswith("call not sent, proxy pa paused") for r in reasons) == 1
    assert sum(r.startswith("not started, proxy pa paused") for r in reasons) == 4
    rows = env.store.rows("verifiers")
    assert sorted(r["model"] for r in rows) == ["m-b1"] * 6 and all(r["delivered"] for r in rows)
    assert len(summary["open_slots"]) == 6 and all(v.startswith("m-a1__") for v in summary["open_slots"])
    assert list(summary["paused_proxies"]) == ["pa"]
    assert (summary["sandbox_paused"], summary["stopped_models"]) == (None, {})
    assert run.exit_code(summary) == 3


@pytest.mark.needs_data
def test_smoke_infra_pause_stops_new_slots_across_models(env):
    # The startup check passes, then the shared sandbox breaks on the first slot's smoke.
    chat = Chat()
    smoke = Smoke(PASSED, ReplayInfraError("runner exited 1: bwrap: creating new namespace failed"))
    summary = env.run(chat=chat, smoke=smoke, cfg=env.configure(concurrency={"pa": 1, "pb": 1}))
    assert "bwrap" in summary["sandbox_paused"]
    assert summary["delivered"] == 0 and env.store.rows("verifiers") == []
    assert len(summary["open_slots"]) == 8
    assert {v.split("__")[0] for v in summary["open_slots"]} == {"m-a1", "m-b1"}
    assert 1 <= len(chat.calls) <= 2  # only slots already in flight on the 2 workers called a model
    assert len(smoke.calls) == 1 + len(chat.calls)
    assert run.exit_code(summary) == 3


@pytest.mark.needs_data
@pytest.mark.parametrize("result", [
    failed("NONZERO_EXIT(1): python3: not found"),
    SmokeResult(True, "PASS", None),
    ReplayInfraError("runner exited 1: bwrap: No permissions to create new namespace"),
    OSError(28, "No space left on device"),
], ids=["not-ok", "wrong-verdict", "infra-error", "unexpected-error"])
def test_failing_startup_smoke_makes_no_chat_calls(env, tasks, result):
    chat, smoke = Chat(), Smoke(result)
    with pytest.raises(run.SandboxPreflightError, match="preflight"):
        env.run(chat=chat, smoke=smoke)
    assert chat.calls == []
    first = stage_tasks("pilot", yaml.safe_load(env.configure().read_text()), tasks, load_split())[0]
    assert smoke.seen == [(first.task_id, SOURCES["always_fail"])]
    assert env.store.rows("verifiers") == [] and env.store.rows("generations") == []


class TaskChat(Chat):
    """Chat whose model `name` writes no code for task `task_id`."""

    def __init__(self, name, task_id, **kw):
        super().__init__(**kw)
        self.name, self.task_id = name, task_id

    def __call__(self, proxy, model, messages):
        out = super().__call__(proxy, model, messages)
        hit = model.name == self.name and self.task_id in messages[0]["content"]
        return reply("no code, sorry") if hit else out


@pytest.mark.needs_data
def test_resume_makes_no_calls(env, tasks):
    first = pilot_task_ids(env, tasks)[0]
    env.run(chat=TaskChat("m-b1", first))
    rows = env.store.rows("verifiers")
    assert len(rows) == 8 and sum(not r["delivered"] for r in rows) == 2  # undelivered slots are final too
    chat, smoke = Chat(), Smoke()
    summary = env.run(chat=chat, smoke=smoke)
    assert chat.calls == [] and smoke.calls == []
    assert (summary["slots"], summary["already_recorded"], summary["delivered"], summary["undelivered"]) == (
        8, 8, 0, 0)
    assert len(env.store.rows("verifiers")) == 8


@pytest.mark.needs_data
def test_run_json_stages_and_plumbing(env, tasks):
    chat, smoke = Chat(), Smoke()
    summary = env.run(chat=chat, smoke=smoke)
    assert (summary["slots"], summary["delivered"], summary["undelivered"]) == (8, 8, 0)
    assert (summary["paused_proxies"], summary["sandbox_paused"]) == ({}, None)
    cfg = yaml.safe_load(env.configure().read_text())
    # the startup sandbox check ran first: always_fail, bundled for the stage's first task
    assert smoke.seen[0] == (stage_tasks("pilot", cfg, tasks, load_split())[0].task_id, SOURCES["always_fail"])
    assert len(smoke.calls) == 1 + 8
    cfg.pop("prompt_freeze_sha")
    assert json.loads((env.run_dir / "run.json").read_text())["config"] == {
        "exp_a": cfg, "prompt_template_sha": PROMPT_TEMPLATE_SHA, "models": {
            "m-a1": {"request_id": "m-a1", "family": "fam-a", "proxy": "pa", "params": {"reasoning_effort": "high"}},
            "m-a2": {"request_id": "m-a2", "family": "fam-a", "proxy": "pa", "params": {}},
            "m-b1": {"request_id": "m-b1", "family": "fam-b", "proxy": "pb", "params": {}}}}
    doc = json.loads((env.run_dir / "run.json").read_text())
    assert doc["identity"] == run.run_identity(cfg, {
        n: ModelSpec(n, n, m["family"], m["proxy"], m["params"])
        for n, m in yaml.safe_load(env.registry.read_text())["models"].items()})
    assert set(doc["identity"]) == {*run.IDENTITY_KEYS, "prompt_template_sha", "models"}
    assert set(doc["identity"]["models"]) == {"m-a1", "m-a2", "m-b1"}
    assert len(doc["identity_sha256"]) == 64
    [st] = env.store.rows("stages")
    assert list(st) == ["stage", "git_head", "prompt_template_sha", "started_at", "proxies"]
    assert (st["stage"], st["prompt_template_sha"]) == ("pilot", PROMPT_TEMPLATE_SHA)
    # declared, not probed: the port from the registry's base URL, the version from models.yaml
    assert st["proxies"] == {"pa": {"port": 9, "version": "v9.9.9"}, "pb": {"port": 10, "version": None}}
    assert re.fullmatch(r"[0-9a-f]{40}", st["git_head"])
    gens = env.store.rows("generations")
    assert {(g["run_id"], g["split"]) for g in gens} == {("run-x", "dev")}
    # each call goes through its model's own proxy; every smoke denies the runs dir
    assert all(p.name == name and p.api_key == FAKE_KEY for name, p in chat.proxies)
    assert smoke.calls and all(env.runs in deny for _, deny in smoke.calls)
    # freezing the prompt later does not lock this run dir out
    env.run(cfg=env.configure(prompt_freeze_sha=PROMPT_TEMPLATE_SHA))
    assert [s["stage"] for s in env.store.rows("stages")] == ["pilot", "pilot"]
    # the proxy key is nowhere in the run dir (blobs are gzipped)
    for p in env.run_dir.rglob("*"):
        if p.is_file():
            data = gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
            assert FAKE_KEY.encode() not in data, p


@pytest.mark.needs_data
def test_proxy_gates_bound_concurrency(env):
    chat = Chat(delay=0.03)
    cfg = env.configure(concurrency={"pa": 1, "pb": 2},
                        stages={"pilot": {"split": "dev", "n_tasks": 3, "k": 2, "models": ["main", "second"]}})
    summary = env.run(chat=chat, cfg=cfg)
    assert summary["delivered"] == 18
    assert chat.peak["pa"] == 1 and 1 <= chat.peak["pb"] <= 2


def test_test_stage_requires_freeze(env):
    chat, smoke = Chat(), Smoke()
    holdout = {"holdout": {"split": "test", "n_tasks": 1, "k": 1, "models": ["main"]}}
    for stage, over in [("test", {}), ("test", {"prompt_freeze_sha": "0" * 64}), ("holdout", {"stages": holdout})]:
        with pytest.raises(RuntimeError, match="prompt_freeze_sha"):
            env.run(stage, chat=chat, smoke=smoke, cfg=env.configure(**over))
    assert chat.calls == [] and smoke.calls == [] and not env.run_dir.exists()


@pytest.mark.needs_data
def test_frozen_test_stage_runs(env):
    summary = env.run("test", cfg=env.configure(prompt_freeze_sha=PROMPT_TEMPLATE_SHA))
    rows = env.store.rows("verifiers")
    assert summary["delivered"] == len(rows) == 2 and {r["split"] for r in rows} == {"test"}


@pytest.mark.needs_data
def test_unexpected_error_aborts_the_stage(env):
    # m-a1's first reply has non-string content (a failure after a paid call that is no one slot's
    # doing); m-b1's first call is in flight meanwhile. It may finish, but no repair turn and no
    # further slot is started.
    bad = reply()
    bad.content = {"parts": ["not a string"]}
    chat = Chat({"m-a1": [bad]}, delays={"m-b1": 0.3})
    smoke = Smoke(PASSED, failed())  # the startup check passes, then every slot would need a repair
    summary = env.run(chat=chat, smoke=smoke, cfg=env.configure(concurrency={"pa": 1, "pb": 1}))
    assert "AttributeError" in summary["aborted"]
    assert (chat.count("m-a1"), chat.count("m-b1")) == (1, 1)
    assert env.store.rows("verifiers") == []
    assert sorted((g["model"], g["turn"], g["outcome"]) for g in env.store.rows("generations")) == [
        ("m-a1", 0, "error"), ("m-b1", 0, "repair_needed")]
    assert len(summary["open_slots"]) == 8
    assert any("call not sent, aborted" in r for r in summary["open_slots"].values())
    assert run.exit_code(summary) == 6


@pytest.mark.needs_data
def test_keyboard_interrupt_starts_no_new_draw_or_repair(env, monkeypatch):
    def interrupted(fs):  # Ctrl-C while the main thread waits for the first slot
        time.sleep(0.1)
        raise KeyboardInterrupt
        yield

    monkeypatch.setattr(run, "as_completed", interrupted)
    chat = Chat(delay=0.3)
    with pytest.raises(KeyboardInterrupt):
        env.run(chat=chat, smoke=Smoke(PASSED, failed()), cfg=env.configure(concurrency={"pa": 1, "pb": 1}))
    # the two slots in flight finish their first call; neither sends its repair turn, nothing else starts
    assert len(chat.calls) == 2
    assert all(g["turn"] == 0 for g in env.store.rows("generations"))
    assert env.store.rows("verifiers") == []


@pytest.mark.needs_data
def test_bad_request_leaves_only_that_slot_open(env, tasks):
    first = pilot_task_ids(env, tasks)[0]

    class OneTaskRejected(Chat):
        def __call__(self, proxy, model, messages):
            out = super().__call__(proxy, model, messages)
            if model.name == "m-a1" and first in messages[0]["content"]:
                raise ChatError("bad_request", 400)
            return out

    summary = env.run(chat=OneTaskRejected(), cfg=env.configure(concurrency={"pa": 1, "pb": 1}))
    assert sorted(summary["open_slots"]) == [f"m-a1__{first}__s0", f"m-a1__{first}__s1"]
    assert all("bad_request (HTTP 400)" in r for r in summary["open_slots"].values())
    assert summary["stopped_models"] == {} and summary["delivered"] == 6
    assert run.exit_code(summary) == 3


@pytest.mark.needs_data
def test_three_consecutive_bad_requests_stop_the_model(env):
    chat = Chat({"m-a1": [ChatError("bad_request", 400)]})
    summary = env.run(chat=chat, cfg=env.configure(concurrency={"pa": 1, "pb": 1}))
    assert chat.count("m-a1") == 3
    assert "3 consecutive bad_request" in summary["stopped_models"]["m-a1"]
    assert len(summary["open_slots"]) == 3 and len(summary["cancelled"]) == 1
    assert all(v.startswith("m-a1__") for v in [*summary["open_slots"], *summary["cancelled"]])
    assert sorted(r["model"] for r in env.store.rows("verifiers")) == ["m-b1"] * 4
    assert run.exit_code(summary) == 2


@pytest.mark.needs_data
def test_systematic_undelivered_stops_the_model(env):
    # m-a1's route answers 200 with no code every time; m-b1 is slower, so m-a1's slots finish in order.
    chat = Chat({"m-a1": [reply("")]}, delays={"m-b1": 0.2})
    summary = env.run(chat=chat, cfg=env.configure(concurrency={"pa": 1, "pb": 1}))
    rows = env.store.rows("verifiers")
    assert sum(r["model"] == "m-a1" and not r["delivered"] for r in rows) == 3
    assert chat.count("m-a1") == 9
    assert summary["stopped_models"]["m-a1"].startswith("systematic_undelivered")
    assert len(summary["cancelled"]) == 1 and summary["cancelled"][0].startswith("m-a1__")
    assert run.exit_code(summary) == 2
    # the recorded slots stay recorded: a rerun only retries the cancelled one
    again = Chat()
    env.run(chat=again, cfg=env.configure(concurrency={"pa": 1, "pb": 1}))
    assert [n for n, _ in again.calls] == ["m-a1"]


@pytest.mark.needs_data
def test_tuning_concurrency_resumes_but_identity_changes_are_refused(env):
    env.run(cfg=env.configure(stages={"pilot": {"split": "dev", "n_tasks": 1, "k": 1, "models": ["main"]}}))
    stages = {"pilot": {"split": "dev", "n_tasks": 1, "k": 1, "models": ["main"]}}
    chat = Chat()
    env.run(chat=chat, cfg=env.configure(stages=stages, concurrency={"pa": 1, "pb": 1}, replay_workers=2,
                                         reviewers=["m-a2"], review={"cap": 5, "n_controls": 1}))
    assert chat.calls == []  # resumed: nothing left to do
    with pytest.raises(ConfigMismatch) as e:
        env.run(chat=chat, cfg=env.configure(stages=stages, max_redraws=5))
    assert e.value.keys == ["max_redraws"] and "max_redraws" in str(e.value)
    with pytest.raises(ConfigMismatch) as e:
        env.run(chat=chat, cfg=env.configure(stages=stages, second_models=["m-a1"]))
    assert e.value.keys == ["models", "second_models"]
    assert chat.calls == []


@pytest.mark.needs_data
def test_split_file_must_match_make_split(env, monkeypatch):
    split = dict(load_split())
    flipped = next(t for t, s in split.items() if s == "test")
    split[flipped] = "dev"
    monkeypatch.setattr(run, "load_split", lambda: split)
    chat, smoke = Chat(), Smoke()
    with pytest.raises(run.ConfigError, match=flipped):
        env.run(chat=chat, smoke=smoke)
    assert chat.calls == [] and smoke.calls == [] and not (env.run_dir / "run.json").exists()


# ---------------------------------------------------------------- CLI


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    return tmp_path / "runs"


@pytest.mark.parametrize("where", ["outside", "runs-itself"])
def test_cli_refuses_a_run_dir_outside_runs(runs, tmp_path, monkeypatch, capsys, where):
    monkeypatch.setattr(run, "verify_dataset", lambda hf: pytest.fail("must not start"))
    run_dir = {"outside": tmp_path / "elsewhere" / "run", "runs-itself": runs}[where]
    assert run.main(["--stage", "pilot", "--run-dir", str(run_dir)]) == 2
    assert "inside" in capsys.readouterr().err
    assert not (tmp_path / "elsewhere").exists() and not (run_dir / run.LOCK_NAME).exists()


def test_cli_exits_4_while_the_lock_is_held(runs, capsys):
    run_dir = runs / "run"
    run_dir.mkdir(parents=True)
    with open(run_dir / ".generation.lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert run.main(["--stage", "pilot", "--run-dir", str(run_dir)]) == 4
    assert ".generation.lock" in capsys.readouterr().err
    assert [p.name for p in run_dir.iterdir()] == [".generation.lock"]


def test_cli_verifies_dataset_then_runs_stage_under_lock(runs, monkeypatch):
    calls = []
    run_dir = runs / "run"

    def fake_stage(stage, rd):
        with open(rd / ".generation.lock", "a") as probe, pytest.raises(BlockingIOError):
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        calls.append(("stage", stage, rd))
        return {"open_slots": {"x": "paused"}, "stopped_models": {}}

    monkeypatch.setattr(run, "verify_dataset", lambda hf: calls.append(("verify", hf)))
    monkeypatch.setattr(run, "run_stage", fake_stage)
    assert run.main(["--stage", "dev", "--run-dir", str(run_dir)]) == 3
    assert calls == [("verify", paths.DATA_DIR / "hf"), ("stage", "dev", run_dir.resolve())]


def test_cli_exits_5_when_the_sandbox_preflight_fails(runs, monkeypatch, capsys):
    def broken_sandbox(stage, rd):
        raise run.SandboxPreflightError("sandbox preflight on t-1: bwrap: No permissions")

    monkeypatch.setattr(run, "verify_dataset", lambda hf: None)
    monkeypatch.setattr(run, "run_stage", broken_sandbox)
    assert run.main(["--stage", "pilot", "--run-dir", str(runs / "run")]) == 5
    err = capsys.readouterr().err
    assert "bwrap: No permissions" in err and "no model was called" in err


@pytest.mark.parametrize("exc,code,message", [
    (KeyboardInterrupt(), 130, "interrupted"),
    (run.ConfigError("stage 'test' generates on the test split, but configs prompt_freeze_sha"), 2,
     "prompt_freeze_sha"),
    (ConfigMismatch(Path("run.json"), ["max_redraws", "stages"]), 7, "max_redraws, stages"),
], ids=["interrupt", "config", "identity"])
def test_cli_exit_codes_for_refusals(runs, monkeypatch, capsys, exc, code, message):
    def refuse(stage, rd):
        raise exc

    monkeypatch.setattr(run, "verify_dataset", lambda hf: None)
    monkeypatch.setattr(run, "run_stage", refuse)
    assert run.main(["--stage", "pilot", "--run-dir", str(runs / "run")]) == code
    assert message in capsys.readouterr().err


def test_cli_dataset_failure_exits_2_without_a_traceback(runs, monkeypatch, capsys):
    def corrupt(hf):
        raise DatasetIntegrityError("sha256 mismatch: data/tasks.parquet")

    monkeypatch.setattr(run, "verify_dataset", corrupt)
    monkeypatch.setattr(run, "run_stage", lambda *a: pytest.fail("no stage"))
    assert run.main(["--stage", "pilot", "--run-dir", str(runs / "run")]) == 2
    err = capsys.readouterr().err
    assert "sha256 mismatch" in err and "nothing was generated" in err and "Traceback" not in err


@pytest.mark.parametrize("proxy_yaml", [None, "server: {port: 9}\naccess: {api-keys: [" + FAKE_KEY + "]\n  bad: ["])
def test_cli_unreadable_proxy_yaml_exits_2(env, monkeypatch, capsys, proxy_yaml):
    # a missing or malformed proxy YAML: one key-free line, exit 2, nothing called
    bad = env.registry.parent / "bad-cpa.yaml"
    if proxy_yaml is not None:
        bad.write_text(proxy_yaml)
    doc = yaml.safe_load(env.registry.read_text())
    doc["proxies"]["pb"]["config"] = str(bad)
    env.registry.write_text(yaml.safe_dump(doc))
    monkeypatch.setattr(run, "verify_dataset", lambda hf: None)
    monkeypatch.setattr(run, "CFG_PATH", env.configure())
    monkeypatch.setattr(run, "REGISTRY_PATH", env.registry)
    monkeypatch.setattr(run.client, "chat", lambda *a: pytest.fail("no model call"))
    monkeypatch.setattr(run.bridge, "smoke", lambda *a: pytest.fail("no smoke"))
    assert run.main(["--stage", "pilot", "--run-dir", str(env.runs / "r2")]) == 2
    err = capsys.readouterr().err
    assert "'pb'" in err and "nothing was generated" in err and "Traceback" not in err and FAKE_KEY not in err
    assert not (env.runs / "r2" / "run.json").exists()


@pytest.mark.needs_data
def test_cli_exits_7_on_another_run_identity(env, monkeypatch, capsys):
    run_dir = env.runs / "r7"
    RunStore(run_dir).init({"exp_a": {}}, identity={"seed": 1})
    monkeypatch.setattr(run, "verify_dataset", lambda hf: None)
    monkeypatch.setattr(run, "CFG_PATH", env.configure())
    monkeypatch.setattr(run, "REGISTRY_PATH", env.registry)
    monkeypatch.setattr(run.client, "chat", lambda *a: pytest.fail("no model call"))
    monkeypatch.setattr(run.bridge, "smoke", lambda *a: pytest.fail("no smoke"))
    assert run.main(["--stage", "pilot", "--run-dir", str(run_dir)]) == 7
    err = capsys.readouterr().err
    assert "differing keys" in err and "seed" in err and "new run dir" in err


@pytest.mark.parametrize("summary,code,message", [
    ({"open_slots": {}, "stopped_models": {}}, 0, ""),
    ({"open_slots": {"a": "x", "b": "y"}, "stopped_models": {}}, 3, "2 slots left open; rerun to resume"),
    ({"open_slots": {"a": "x"}, "stopped_models": {}, "paused_proxies": {"pb": "m-b1: exhausted"},
      "sandbox_paused": None}, 3, "paused proxy pb: m-b1: exhausted"),
    ({"open_slots": {"a": "x"}, "stopped_models": {}, "paused_proxies": {}, "sandbox_paused": "bwrap: x"}, 3,
     "sandbox paused: bwrap: x"),
    ({"open_slots": {"a": "x"}, "stopped_models": {"m-a1": "model_unavailable (HTTP 404)"}}, 2,
     "m-a1: model_unavailable (HTTP 404)"),
    ({"open_slots": {"a": "x"}, "stopped_models": {"m-a1": "x"}, "aborted": "m-b1__t__s0: OSError: disk"}, 6,
     "aborted on an unexpected error: m-b1__t__s0: OSError: disk"),
])
def test_exit_codes(summary, code, message, capsys):
    assert run.exit_code(summary) == code
    assert message in capsys.readouterr().out
