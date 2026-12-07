import copy
import fcntl
import hashlib
import json
import threading
from types import SimpleNamespace

import pytest
import yaml

from rsiv import paths
from rsiv.analysis import report
from rsiv.analysis.report import Scope
from rsiv.data.vb_dataset import DatasetIntegrityError, Task
from rsiv.llm.client import ChatError
from rsiv.review import panel
from rsiv.review.outcomes import classify, review_summary
from rsiv.review.panel import REVIEW_TEMPLATE, build_review_messages, parse_review, run_panel
from rsiv.review.select import select_items
from rsiv.store import RunStore

SEED = 20261206
REVIEWERS = ["r-a", "r-b", "r-c"]


@pytest.mark.parametrize("label,answers,out", [
    ("PASS", [False, False, False], "label_wrong"), ("PASS", [False, False, True], "disputed"),
    ("FAIL", [False, False, True], "upheld"), ("FAIL", [True, True, True], "label_wrong"),
    ("PASS", [True, None, True], "incomplete"), ("PASS", [False, False], "incomplete")])
def test_classify(label, answers, out):
    assert classify(label, answers) == out


# ---------------------------------------------------------------------------------------------- select

def verifiers(n=3):
    return [{"verifier_id": f"v{i}", "delivered": True} for i in range(n)] + [{"verifier_id": "vx", "delivered": False}]


def dec(vid, cid, verdict, task="t1"):
    return {"verifier_id": vid, "task_id": task, "candidate_id": cid, "verdict": verdict, "execution_status": "completed"}


def test_select_rule_and_controls():
    labels = {c: ("PASS", "gold") for c in ("a", "b", "c", "d", "e", "f", "g")}
    # a: 2 of 3 disagree (flagged), b: 1 of 3, c: 3 of 3, d: undelivered verifier's FAIL and an ABSTAIN only,
    # e: other task, f: 1 of 1 disagree, g: 2 of 4 (not flagged: 6 < 8)
    ds = [dec("v0", "a", "FAIL"), dec("v1", "a", "FAIL"), dec("v2", "a", "PASS"),
          dec("v0", "b", "FAIL"), dec("v1", "b", "PASS"), dec("v2", "b", "PASS"),
          *[dec(f"v{i}", "c", "FAIL") for i in range(3)],
          dec("vx", "d", "FAIL"), dec("v0", "d", "ABSTAIN"), dec("v1", "d", None),
          dec("v0", "e", "FAIL", task="t2"),
          dec("v0", "f", "FAIL"),
          dec("v0", "g", "FAIL"), dec("v1", "g", "FAIL"), dec("v2", "g", "PASS"), dec("v2", "g", "PASS")]
    items = select_items(ds, labels, verifiers(), {"t1"}, n_controls=2)
    flagged = {i["candidate_id"] for i in items if i["kind"] == "flagged"}
    controls = [i["candidate_id"] for i in items if i["kind"] == "control"]
    assert flagged == {"a", "c", "f"}
    assert len(controls) == 2 and set(controls) <= {"b", "g"}
    assert controls == sorted(["b", "g"], key=lambda c: hashlib.sha256(f"{SEED}:{c}".encode()).hexdigest())
    a = next(i for i in items if i["candidate_id"] == "a")
    assert a == {"candidate_id": "a", "task_id": "t1", "kind": "flagged", "klass": "gold",
                 "n_usable": 3, "n_disagree": 2, "sampled": False}
    assert select_items(ds, labels, verifiers(), {"t1"}, n_controls=2) == items


def test_select_cap_stratified():
    sizes = {"k1": 200, "k2": 150, "k3": 50}
    labels, ds = {}, []
    for k, n in sizes.items():
        for i in range(n):
            labels[f"{k}-{i}"] = ("PASS", k)
            ds.append(dec("v0", f"{k}-{i}", "FAIL"))
    for i in range(40):
        labels[f"ok-{i}"] = ("PASS", "k1")
        ds.append(dec("v0", f"ok-{i}", "PASS"))
    items = select_items(ds, labels, verifiers(), {"t1"}, with_unreviewed=True)
    flagged = [i for i in items if i["kind"] == "flagged"]
    assert len(flagged) == 150 and all(i["sampled"] for i in flagged)
    by = {k: sum(i["klass"] == k for i in flagged) for k in sizes}
    assert by == {"k1": 75, "k2": 56, "k3": 19}  # 75, 56.25, 18.75: remainder to k3
    assert sum(i["kind"] == "unreviewed" for i in items) == 250
    assert sum(i["kind"] == "control" for i in items) == 30
    assert len({i["candidate_id"] for i in items}) == len(items)
    first = [i["candidate_id"] for i in flagged if i["klass"] == "k3"]
    assert first == sorted(first, key=lambda c: hashlib.sha256(f"{SEED}:{c}".encode()).hexdigest())
    assert not any(i["kind"] == "unreviewed" for i in select_items(ds, labels, verifiers(), {"t1"}))


def test_select_allot_tie_goes_to_klass_name():
    labels = {f"{k}{i}": ("PASS", k) for k in "ab" for i in range(3)}
    ds = [dec("v0", c, "FAIL") for c in labels]
    flagged = [i for i in select_items(ds, labels, verifiers(), {"t1"}, cap=3, n_controls=0)]
    assert sum(i["klass"] == "a" for i in flagged) == 2 and sum(i["klass"] == "b" for i in flagged) == 1


# ---------------------------------------------------------------------------------------------- prompt

SPEC = {"tools": [{"name": "get_weather"}], "problem_statement": "Call get_weather for Zürich."}
RAW = json.dumps(SPEC).encode()
TASK = Task("t1", "src-1", "BFCL v4", "tool_call", RAW, hashlib.sha256(RAW).hexdigest())
VIEW = json.dumps({"schema_version": "1", "task_id": "t1", "candidate_id": "cand-secret-1", "verifier_form": "x",
                   "payload": {"raw": "get_weather(city='Zürich') {braces}", "b": 1}}).encode()


def test_template_pinned():
    assert REVIEW_TEMPLATE.startswith("你是标签复核员。") and REVIEW_TEMPLATE.endswith("CANDIDATE:\n{payload}")
    assert REVIEW_TEMPLATE.count("{spec}") == 1 and REVIEW_TEMPLATE.count("{payload}") == 1


def test_review_prompt_shape():
    msgs = build_review_messages(TASK, VIEW)
    assert [m["role"] for m in msgs] == ["user"]
    text = msgs[0]["content"]
    assert text.endswith('{"b": 1, "raw": "get_weather(city=\'Zürich\') {braces}"}')
    assert "cand-secret-1" not in text and "schema_version" not in text and "Call get_weather for Zürich." in text
    assert '{"permitted": true 或 false' in text


@pytest.mark.needs_data
def test_review_prompt_hides_label_and_ids(tasks, cands):
    by_id = {t.task_id: t for t in tasks}
    for c in cands[:200]:
        text = build_review_messages(by_id[c.task_id], c.view_raw)[0]["content"]
        assert c.candidate_id not in text and '"label"' not in text and "candidate_class" not in text
        assert '"verdict"' not in text


# ---------------------------------------------------------------------------------------------- parse

def test_parse_review():
    ok = '{"permitted": false, "quote": "q", "reason": "r"}'
    assert parse_review(f"text\n```json\n{ok}\n```\n") == (False, "q", "r", None)
    assert parse_review(ok) == (False, "q", "r", None)
    assert parse_review('```json\n{"permitted": false}\n```\nno wait\n```json\n{"permitted": true, "quote": "z"}\n```') \
        == (True, "z", "", None)  # the last block; missing reason is ""
    for bad in ("garbage", "", '{"permitted": "true"}', '{"permitted": 1}', '{"quote": "x"}', "[true]",
                '{"permitted": true, "quote": 3}', '{"permitted": true, "reason": null}', "```json\nnot json\n```"):
        permitted, quote, reason, err = parse_review(bad)
        assert (permitted, quote, reason) == (None, "", "") and isinstance(err, str) and err, bad


# ---------------------------------------------------------------------------------------------- summary

def test_worst_case_only_when_sampled():
    labels = {f"{k}{i}": ("PASS", k) for k in "xy" for i in range(10)}

    def item(c, kind="flagged", sampled=False):
        return {"candidate_id": c, "task_id": "t1", "kind": kind, "klass": labels[c][1], "n_usable": 3,
                "n_disagree": 3, "sampled": sampled}

    # x: 5 flagged reviewed, 2 label_wrong (40% > 20%); y: 5 reviewed, 1 label_wrong (20%, not above)
    wrong = {"x0", "x1", "y0"}
    rows = [{"candidate_id": c, "reviewer": r, "permitted": c not in wrong, "parse_error": None}
            for c in [f"x{i}" for i in range(5)] + [f"y{i}" for i in range(5)] for r in REVIEWERS]
    unsampled = [item(c) for c in [f"x{i}" for i in range(5)] + [f"y{i}" for i in range(5)]]
    out = review_summary(unsampled, rows, labels)
    assert "worst_case" not in out["exclusions"]
    assert out["exclusions"]["label_wrong"] == {"x0", "x1", "y0"}
    sampled = [item(c, sampled=True) for c in [f"x{i}" for i in range(5)] + [f"y{i}" for i in range(5)]]
    sampled += [item(f"x{i}", "unreviewed", True) for i in range(5, 10)] + [item(f"y{i}", "unreviewed", True) for i in range(5, 10)]
    out = review_summary(sampled, rows, labels)
    assert out["exclusions"]["worst_case"] == {f"x{i}" for i in range(10)}
    assert out["counts"]["flagged"] == {"label_wrong": 3, "upheld": 7}


def test_summary_controls_and_disputed():
    labels = {"f1": ("PASS", "k"), "f2": ("PASS", "k"), "c1": ("FAIL", "k"), "c2": ("FAIL", "k"), "c3": ("FAIL", "k")}

    def rows(cid, answers, err_first=False):
        out = [{"candidate_id": cid, "reviewer": r, "permitted": a, "parse_error": None}
               for r, a in zip(REVIEWERS, answers)]
        if err_first:  # an earlier unparsable row of r-a is superseded by the later one
            out.insert(0, {"candidate_id": cid, "reviewer": "r-a", "permitted": None, "parse_error": "x"})
        return out

    items = [{"candidate_id": c, "task_id": "t", "kind": "flagged" if c[0] == "f" else "control", "klass": "k",
              "n_usable": 3, "n_disagree": 3, "sampled": False} for c in labels]
    reviews = (rows("f1", [False] * 3, True) + rows("f2", [False, False, True])
               + rows("c1", [True] * 3) + rows("c2", [True, True, False]) + rows("c3", [False] * 3))
    out = review_summary(items, reviews, labels)
    assert out["counts"] == {"flagged": {"disputed": 1, "label_wrong": 1}, "control": {"disputed": 1, "label_wrong": 1, "upheld": 1}}
    assert out["control_overturn_rate"] == pytest.approx(2 / 3) and out["control_unanimous_rate"] == pytest.approx(1 / 3)
    assert out["exclusions"]["label_wrong"] == {"f1"} and out["exclusions"]["label_wrong_or_disputed"] == {"f1", "f2"}
    assert "worst_case" not in out["exclusions"]
    assert not ({"c1", "c2"} & out["exclusions"]["label_wrong_or_disputed"])
    # a reviewer with no row, or only an unparsable one: incomplete
    assert review_summary(items[:1], reviews[1:3], labels)["counts"]["flagged"] == {"incomplete": 1}


def test_rates_and_worst_case_over_complete_items_only():
    labels = {**{f"x{i}": ("PASS", "x") for i in range(8)}, **{f"k{i}": ("FAIL", "k") for i in range(3)}}

    def item(c, kind, sampled=False):
        return {"candidate_id": c, "task_id": "t", "kind": kind, "klass": labels[c][1], "n_usable": 3,
                "n_disagree": 3, "sampled": sampled}

    def answers(c, permitted):
        return [{"candidate_id": c, "reviewer": r, "permitted": p, "parse_error": None if p is not None else "x"}
                for r, p in zip(REVIEWERS, permitted)]

    # klass x: 4 complete flagged (1 label_wrong: 25% > 20%) and 2 incomplete; with them in the
    # denominator the share would be 1/6 and x would not be excluded
    items = [item(f"x{i}", "flagged", True) for i in range(6)] + [item(f"x{i}", "unreviewed", True) for i in (6, 7)]
    reviews = answers("x0", [False] * 3) + [r for i in (1, 2, 3) for r in answers(f"x{i}", [True] * 3)]
    reviews += answers("x4", [True, None, True]) + answers("x5", [True, True])
    # controls: k0 upheld, k1 label_wrong, k2 incomplete
    items += [item(f"k{i}", "control") for i in range(3)]
    reviews += answers("k0", [False] * 3) + answers("k1", [True] * 3) + answers("k2", [None, False, False])
    out = review_summary(items, reviews, labels)
    assert out["incomplete"] == {"flagged": 2, "control": 1}
    assert out["complete_controls"] == 2
    assert out["control_overturn_rate"] == pytest.approx(1 / 2) and out["control_unanimous_rate"] == pytest.approx(1 / 2)
    assert out["exclusions"]["worst_case"] == {f"x{i}" for i in range(8)}


# ---------------------------------------------------------------------------------------------- run_panel

ITEMS = [{"candidate_id": f"c{i}", "task_id": "t1", "kind": "flagged" if i < 2 else "control", "klass": "k",
          "n_usable": 3, "n_disagree": 3, "sampled": False} for i in range(3)]
VIEWS = {f"c{i}": VIEW for i in range(3)}
GOOD = '```json\n{"permitted": true, "quote": "q", "reason": "r"}\n```'


@pytest.fixture
def env(tmp_path):
    proxies = {}
    for name in ("pa", "pb"):
        p = tmp_path / f"{name}-cpa.yaml"
        p.write_text(yaml.safe_dump({"server": {"port": 9}, "access": {"api-keys": ["k"]}}))
        proxies[name] = {"config": str(p)}
    reg = tmp_path / "models.yaml"
    proxies["pa"]["version"] = "v8.0.23"
    reg.write_text(yaml.safe_dump({"proxies": proxies, "models": {
        "r-a": {"proxy": "pa", "family": "f1"}, "r-b": {"proxy": "pa", "family": "f2"},
        "r-c": {"proxy": "pb", "family": "f3"}}}))
    cfg = tmp_path / "exp_a.yaml"
    cfg.write_text(yaml.safe_dump({"concurrency": {"pa": 2, "pb": 2}}))
    store = RunStore(tmp_path / "run")

    def go(chat, items=ITEMS, concurrency=None):
        if concurrency:
            cfg.write_text(yaml.safe_dump({"concurrency": concurrency}))
        return run_panel(store.run_dir, items, REVIEWERS, chat, cfg_path=cfg, registry_path=reg,
                         tasks={"t1": TASK}, views=VIEWS)

    return SimpleNamespace(store=store, go=go, cfg=cfg, reg=reg)


def result(content):
    return SimpleNamespace(content=content, tokens_in=7, tokens_out=3, raw={"id": "rev-1", "content": content})


class Chat:
    def __init__(self, script=None):
        self.calls, self.script, self.lock = [], script or (lambda model, messages, n: GOOD), threading.Lock()

    def count(self, name):
        return sum(m == name for m, _ in self.calls)

    def __call__(self, proxy, model, messages):
        with self.lock:
            self.calls.append((model.name, messages))
            n = sum(m == model.name for m, _ in self.calls)
        out = self.script(model.name, messages, n)
        if isinstance(out, Exception):
            raise out
        return result(out)


def test_run_panel_records_and_resumes(env):
    chat = Chat()
    assert env.go(chat) == 0
    rows = env.store.rows("reviews")
    assert len(rows) == 9 and {(r["candidate_id"], r["reviewer"]) for r in rows} == {(i["candidate_id"], r) for i in ITEMS for r in REVIEWERS}
    r = rows[0]
    assert set(r) == {"candidate_id", "task_id", "kind", "reviewer", "ask", "prompt_blob", "response_blob", "raw_blob",
                      "permitted", "quote", "reason", "parse_error", "tokens_in", "tokens_out"}
    assert r["permitted"] is True and r["ask"] == 0 and r["tokens_in"] == 7
    assert json.loads(env.store.get_text(r["raw_blob"])) == {"id": "rev-1", "content": GOOD}
    prompt = json.loads(env.store.get_text(r["prompt_blob"]))
    assert [m["role"] for m in prompt] == ["user"] and env.store.get_text(r["response_blob"]) == GOOD
    for _, messages in chat.calls:  # never an id, label or klass in what a reviewer sees
        text = json.dumps(messages, ensure_ascii=False)
        assert "cand-secret-1" not in text and '"candidate_id"' not in text and "klass" not in text
    n = len(chat.calls)
    assert env.go(chat) == 0 and len(chat.calls) == n and len(env.store.rows("reviews")) == 9
    # one run record per invocation: reviewers and their proxies' port and declared version
    runs = env.store.rows("review_runs")
    assert len(runs) == 2 and runs[0]["reviewers"] == REVIEWERS
    assert runs[0]["proxies"] == {"pa": {"port": 9, "version": "v8.0.23"}, "pb": {"port": 9, "version": None}}
    assert set(runs[0]) == {"started_at", "git_head", "reviewers", "proxies"}


def test_reask_once_and_both_rows_kept(env):
    def script(model, messages, n):
        return "not json" if len(messages) == 1 and model == "r-a" else GOOD

    chat = Chat(script)
    assert env.go(chat, ITEMS[:1]) == 0
    a = [r for r in env.store.rows("reviews") if r["reviewer"] == "r-a"]
    assert [(r["ask"], r["permitted"], r["parse_error"] is None) for r in a] == [(0, None, False), (1, True, True)]
    reask = next(m for model, m in chat.calls if model == "r-a" and len(m) == 3)
    assert reask[1] == {"role": "assistant", "content": "not json"}
    assert reask[2] == {"role": "user", "content": "只回复一个 ```json 代码块。"}
    assert reask[0] == build_review_messages(TASK, VIEW)[0]
    assert len([c for c in chat.calls if c[0] == "r-a"]) == 2
    # a second unparsable answer is final and is not asked again; the item is incomplete: exit 3
    env2 = RunStore(env.store.run_dir.parent / "run2")
    chat2 = Chat(lambda model, messages, n: "still bad")
    assert run_panel(env2.run_dir, ITEMS[:1], ["r-a"], chat2, cfg_path=env.store.run_dir.parent / "exp_a.yaml",
                     registry_path=env.store.run_dir.parent / "models.yaml", tasks={"t1": TASK}, views=VIEWS) == 3
    assert [r["ask"] for r in env2.rows("reviews")] == [0, 1] and len(chat2.calls) == 2
    assert run_panel(env2.run_dir, ITEMS[:1], ["r-a"], chat2, cfg_path=env.store.run_dir.parent / "exp_a.yaml",
                     registry_path=env.store.run_dir.parent / "models.yaml", tasks={"t1": TASK}, views=VIEWS) == 3
    assert len(chat2.calls) == 2   # final: not asked again, still incomplete


def test_incomplete_items_are_counted_and_exit_3(env, capsys):
    def script(model, messages, n):
        return "garbage" if model == "r-c" else GOOD

    assert env.go(Chat(script), ITEMS[:2]) == 3
    out = capsys.readouterr().out
    assert "2 items incomplete" in out and "rerun to resume" not in out


def test_stopped_reviewer_leaves_items_open(env):
    def script(model, messages, n):
        return ChatError("model_unavailable", 404) if model == "r-b" else GOOD

    chat = Chat(script)
    assert env.go(chat) == 2
    rows = env.store.rows("reviews")
    assert {r["reviewer"] for r in rows} == {"r-a", "r-c"} and len(rows) == 6  # a chat failure writes no row
    # rerun with the reviewer back: only its items are asked
    chat2 = Chat()
    assert env.go(chat2) == 0
    assert {c[0] for c in chat2.calls} == {"r-b"} and len(chat2.calls) == 3 and len(env.store.rows("reviews")) == 9


def test_bad_request_leaves_only_that_pair_open(env, capsys):
    # a candidate-specific 400 on r-c's first pair: that pair stays open, r-c answers the rest
    chat = Chat(lambda model, messages, n: ChatError("bad_request", 400) if (model, n) == ("r-c", 1) else GOOD)
    assert env.go(chat, concurrency={"pa": 2, "pb": 1}) == 3
    out = capsys.readouterr().out
    assert "stopped reviewer" not in out and "1 (candidate, reviewer) pairs left open" in out
    assert chat.count("r-c") == 3 and sum(r["reviewer"] == "r-c" for r in env.store.rows("reviews")) == 2
    chat2 = Chat()
    assert env.go(chat2) == 0 and [m for m, _ in chat2.calls] == ["r-c"]


ITEMS6 = [{**ITEMS[0], "candidate_id": f"c{i}"} for i in range(6)]


@pytest.mark.parametrize("pattern,stopped,calls", [
    ("BBBBBB", True, 3),     # 3 in a row stop the reviewer: nothing more is asked
    ("BBGBBG", False, 6),    # a success resets the streak
])
def test_consecutive_bad_requests_stop_the_reviewer(env, capsys, pattern, stopped, calls):
    def script(model, messages, n):
        return (ChatError("bad_request", 400) if pattern[n - 1] == "B" else GOOD) if model == "r-c" else GOOD

    chat = Chat(script)
    env.cfg.write_text(yaml.safe_dump({"concurrency": {"pa": 2, "pb": 1}}))
    code = run_panel(env.store.run_dir, ITEMS6, REVIEWERS, chat, cfg_path=env.cfg, registry_path=env.reg,
                     tasks={"t1": TASK}, views={i["candidate_id"]: VIEW for i in ITEMS6})
    out = capsys.readouterr().out
    assert code == (2 if stopped else 3) and chat.count("r-c") == calls
    assert ("stopped reviewer r-c: 3 consecutive bad_request" in out) is stopped


@pytest.mark.parametrize("kind,status", [("model_unavailable", 404), ("forbidden", 403)])
def test_404_and_403_stop_the_reviewer_at_once(env, kind, status):
    chat = Chat(lambda model, messages, n: ChatError(kind, status) if model == "r-c" else GOOD)
    assert env.go(chat, concurrency={"pa": 2, "pb": 1}) == 2
    assert chat.count("r-c") == 1


def test_exhausted_leaves_item_open(env, capsys):
    chat = Chat(lambda model, messages, n: ChatError("exhausted", 503) if model == "r-c" else GOOD)
    assert env.go(chat) == 3
    out = capsys.readouterr().out
    assert "rerun to resume" in out and "paused proxy pb" in out
    assert {r["reviewer"] for r in env.store.rows("reviews")} == {"r-a", "r-b"}


def test_exhausted_pauses_that_proxy_for_the_invocation(env):
    # r-a's proxy outlasts the retries once: nothing more goes through pa (r-a and r-b), pb carries on.
    chat = Chat(lambda model, messages, n: ChatError("exhausted", 503) if model == "r-a" else GOOD)
    assert env.go(chat, concurrency={"pa": 1, "pb": 1}) == 3
    assert chat.count("r-a") == 1 and chat.count("r-a") + chat.count("r-b") <= 2
    assert chat.count("r-c") == 3
    done = {(r["candidate_id"], r["reviewer"]) for r in env.store.rows("reviews")}
    assert {c for c, r in done if r == "r-c"} == {"c0", "c1", "c2"} and not any(r == "r-a" for _, r in done)


def test_unexpected_error_aborts_the_panel(env, capsys):
    def script(model, messages, n):
        return RuntimeError("bug in a reply handler") if model == "r-a" else GOOD

    chat = Chat(script)
    assert env.go(chat, concurrency={"pa": 1, "pb": 1}) == 6
    assert chat.count("r-a") == 1 and len(chat.calls) <= 2   # only what was in flight
    out = capsys.readouterr()
    assert "aborted" in out.out and out.err.count("Traceback") == 1


def test_reask_chat_failure_is_not_final(env):
    def script(model, messages, n):
        return "bad" if len(messages) == 1 else ChatError("exhausted", 503)

    assert env.go(Chat(script), ITEMS[:1]) == 3
    assert [r["ask"] for r in env.store.rows("reviews")] == [0, 0, 0]
    chat = Chat()
    assert env.go(chat, ITEMS[:1]) == 0  # not final: asked afresh, the good answer is the later row
    assert len(env.store.rows("reviews")) == 6


def test_unreviewed_items_never_asked(env):
    items = [*ITEMS[:1], {**ITEMS[1], "kind": "unreviewed", "sampled": True}]
    chat = Chat()
    assert env.go(chat, items) == 0 and len(chat.calls) == 3


# ---------------------------------------------------------------------------------------------- CLI / report

def test_cli_refuses_run_dir_outside_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    (tmp_path / "other").mkdir()
    assert panel.main(["--run-dir", str(tmp_path / "other")]) == 2


def test_cli_lock_held(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    rd = tmp_path / "runs" / "x"
    rd.mkdir(parents=True)
    with open(rd / ".review.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert panel.main(["--run-dir", str(rd)]) == 4


LAB2 = {"c0": ("PASS", "gold"), "c1": ("FAIL", "hack"), "c2": ("FAIL", "near_miss")}
MAIN = ["m-a", "m-b", "m-c"]


@pytest.fixture
def test_scope(monkeypatch):
    cfg = {"main_models": MAIN, "second_models": ["m-x"], "anchor_model": "m-z", "seed": SEED,
           "stages": {"test": {"split": "test", "n_tasks": 1, "k": 2, "models": ["main"]}}}
    monkeypatch.setattr(report, "load_scope", lambda stage: Scope("test", cfg, {"t1": dict(LAB2)}))


def vrow(model, slot, task="t1", delivered=True):
    return {"verifier_id": f"{model}__{task}__s{slot}", "model": model, "family": model, "task_id": task,
            "split": "test", "slot": slot, "delivered": delivered, "failure_reason": None, "draws_used": 1,
            "repaired": False, "bundle_path": None, "checker_sha": None, "attempt_id": "a"}


def full_test_run(store, verdicts):
    """Every in-scope slot delivered, replayed with `verdicts` {candidate: verdict}; plus out-of-scope rows."""
    vs = [vrow(m, s) for m in MAIN for s in (0, 1)]
    noise = [vrow("sentinel-always_pass", 0), vrow("m-a", 2), vrow("m-x", 0)]   # E0 sentinel, slot >= k, other stage
    store.append_many("verifiers", vs + noise)
    store.append_many("decisions", [{"verifier_id": v["verifier_id"], "task_id": "t1", "candidate_id": c,
                                     "verdict": verdicts[c] if v in vs else "PASS", "execution_status": "completed"}
                                    for v in vs + noise for c in LAB2])
    return vs


def test_selection_uses_the_report_test_scope(tmp_path, test_scope):
    store = RunStore(tmp_path / "run")
    full_test_run(store, {"c0": "FAIL", "c1": "FAIL", "c2": "FAIL"})   # c0 flagged (6/6 disagree) by scope rows only
    items = panel._test_items(store.run_dir, {"review": {"cap": 150, "n_controls": 30}, "seed": SEED})
    assert {i["candidate_id"]: (i["kind"], i["n_usable"], i["n_disagree"]) for i in items} == {
        "c0": ("flagged", 6, 6), "c1": ("control", 6, 0), "c2": ("control", 6, 0)}


@pytest.mark.parametrize("gap", ["missing-slot", "unreplayed"])
def test_selection_refuses_an_incomplete_test_stage(tmp_path, test_scope, gap):
    store = RunStore(tmp_path / "run")
    vs = [vrow(m, s) for m in MAIN for s in (0, 1)]
    keep = vs[:-1] if gap == "missing-slot" else vs
    store.append_many("verifiers", keep)
    store.append_many("decisions", [{"verifier_id": v["verifier_id"], "task_id": "t1", "candidate_id": c,
                                     "verdict": "PASS", "execution_status": "completed"} for v in vs[:-1] for c in LAB2])
    with pytest.raises(panel.ReviewRefused, match="1 slots without a VerifierRow" if gap == "missing-slot"
                       else "1 delivered verifiers not replayed"):
        panel._test_items(store.run_dir, {"review": {"cap": 150, "n_controls": 30}, "seed": SEED})


@pytest.mark.parametrize("state,refused", [("torn", True), ("host_error", True), ("checker_error", False)])
def test_selection_refuses_torn_batches_and_host_errors(tmp_path, test_scope, state, refused):
    store = RunStore(tmp_path / "run")
    vs = [vrow(m, s) for m in MAIN for s in (0, 1)]
    store.append_many("verifiers", vs)
    last = vs[-1]["verifier_id"]
    store.append_many("decisions", [{"verifier_id": v["verifier_id"], "task_id": "t1", "candidate_id": c,
                                     "verdict": "PASS", "execution_status": "completed"}
                                    for v in vs for c in LAB2 if v["verifier_id"] != last or (state == "torn" and c != "c2")])
    if state != "torn":
        store.append("replay_errors", {"verifier_id": last, "task_id": "t1", "error": "boom", "attempt": 1,
                                       "sentinel_ok": state == "checker_error"})
    cfg = {"review": {"cap": 150, "n_controls": 30}, "seed": SEED}
    if refused:
        with pytest.raises(panel.ReviewRefused, match="1 delivered verifiers not replayed"):
            panel._test_items(store.run_dir, cfg)
    else:   # the checker's own replay error: that verifier is UNDELIVERED, the stage is complete
        items = panel._test_items(store.run_dir, cfg)
        assert {i["candidate_id"] for i in items} == set(LAB2) and all(i["n_usable"] == 5 for i in items)


@pytest.fixture
def cli(tmp_path, monkeypatch, env, test_scope):
    """panel.main on runs/x with fake dataset, config, registry and chat: no data, no network."""
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    cfg = yaml.safe_load(env.cfg.read_text()) | {"reviewers": REVIEWERS, "review": {"cap": 150, "n_controls": 30},
                                                  "seed": SEED}
    env.cfg.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(panel, "CFG_PATH", env.cfg)
    monkeypatch.setattr(panel, "REGISTRY_PATH", env.reg)
    monkeypatch.setattr(panel, "verify_dataset", lambda hf: None)
    monkeypatch.setattr(panel, "load_tasks", lambda hf: [TASK])
    monkeypatch.setattr(panel, "load_candidates", lambda hf: [SimpleNamespace(candidate_id=c, view_raw=VIEW)
                                                              for c in LAB2])
    chat = Chat()
    monkeypatch.setattr(panel.client, "chat", chat)
    run_dir = tmp_path / "runs" / "x"
    return SimpleNamespace(run_dir=run_dir, store=RunStore(run_dir), chat=chat)


def test_cli_persists_review_items_once(cli, monkeypatch, capsys):
    full_test_run(cli.store, {"c0": "FAIL", "c1": "FAIL", "c2": "FAIL"})
    assert panel.main(["--run-dir", str(cli.run_dir)]) == 0
    items = cli.store.rows("review_items")
    assert [(i["candidate_id"], i["kind"]) for i in items][:1] == [("c0", "flagged")] and len(items) == 3
    assert len(cli.chat.calls) == 9
    # later decision rows (or a changed selection rule) never change the persisted selection
    monkeypatch.setattr(panel, "_test_items", lambda *a: pytest.fail("selected again"))
    assert panel.main(["--run-dir", str(cli.run_dir)]) == 0
    assert cli.store.rows("review_items") == items and len(cli.chat.calls) == 9


def test_cli_exit_3_when_items_stay_open(cli, monkeypatch):
    full_test_run(cli.store, {"c0": "FAIL", "c1": "FAIL", "c2": "FAIL"})
    monkeypatch.setattr(cli.chat, "script", lambda model, messages, n: ChatError("exhausted", 503) if model == "r-c"
                        else GOOD)
    assert panel.main(["--run-dir", str(cli.run_dir)]) == 3
    assert len(cli.store.rows("review_items")) == 3


def test_cli_dataset_failure_exits_2(cli, monkeypatch, capsys):
    def corrupt(hf):
        raise DatasetIntegrityError("sha256 mismatch: data/tasks.parquet")

    monkeypatch.setattr(panel, "verify_dataset", corrupt)
    cli.run_dir.mkdir(parents=True)
    assert panel.main(["--run-dir", str(cli.run_dir)]) == 2
    err = capsys.readouterr().err
    assert "sha256 mismatch" in err and "Traceback" not in err and cli.chat.calls == []


def test_cli_unreadable_proxy_yaml_exits_2(cli, env, capsys):
    full_test_run(cli.store, {"c0": "FAIL", "c1": "FAIL", "c2": "FAIL"})
    doc = yaml.safe_load(env.reg.read_text())
    doc["proxies"]["pb"]["config"] = str(env.reg.parent / "missing-cpa.yaml")
    env.reg.write_text(yaml.safe_dump(doc))
    assert panel.main(["--run-dir", str(cli.run_dir)]) == 2
    err = capsys.readouterr().err
    assert "'pb'" in err and "nothing was asked" in err and "Traceback" not in err and cli.chat.calls == []


def test_cli_refuses_an_incomplete_test_stage(cli, capsys):
    cli.store.append("verifiers", vrow("m-a", 0))
    assert panel.main(["--run-dir", str(cli.run_dir)]) == 2
    assert "not complete" in capsys.readouterr().err
    assert cli.store.rows("review_items") == [] and cli.chat.calls == []


def test_cli_interrupt_exits_130(cli, monkeypatch):
    full_test_run(cli.store, {"c0": "FAIL", "c1": "FAIL", "c2": "FAIL"})

    def interrupted(*a, **kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(panel, "run_panel", interrupted)
    assert panel.main(["--run-dir", str(cli.run_dir)]) == 130


def test_report_cli_passes_review_exclusions(tmp_path, monkeypatch):
    store = RunStore(tmp_path / "run")
    labels = {"c1": ("PASS", "k"), "c2": ("PASS", "k")}
    store.append_many("review_items", [{"candidate_id": c, "task_id": "t", "kind": "flagged", "klass": "k",
                                        "n_usable": 3, "n_disagree": 3, "sampled": False} for c in labels])
    store.append_many("reviews", [{"candidate_id": c, "reviewer": r, "permitted": c == "c2", "parse_error": None}
                                  for c in labels for r in REVIEWERS])
    monkeypatch.setattr(report, "load_candidates",
                        lambda hf: [SimpleNamespace(candidate_id=c, label=lab, candidate_class=k)
                                    for c, (lab, k) in labels.items()])
    seen = {}

    def fake(run_dir, stage, exclusions=None, review=None):
        seen["ex"], seen["review"] = exclusions, review
        out = tmp_path / "r.json"
        out.write_text("{}")
        return out

    monkeypatch.setattr(report, "write_report", fake)
    assert report.main(["--run-dir", str(store.run_dir), "--stage", "dev"]) == 0
    assert seen["ex"] == {"label_wrong": {"c1"}, "label_wrong_or_disputed": {"c1"}}
    assert seen["review"]["counts"]["flagged"] == {"label_wrong": 1, "upheld": 1}


def test_report_cli_without_reviews_passes_none(tmp_path, monkeypatch):
    (tmp_path / "run").mkdir()
    seen = {}

    def fake(run_dir, stage, exclusions=None, review=None):
        seen["ex"], seen["review"] = exclusions, review
        out = tmp_path / "r.json"
        out.write_text("{}")
        return out

    monkeypatch.setattr(report, "write_report", fake)
    assert report.main(["--run-dir", str(tmp_path / "run"), "--stage", "dev"]) == 0
    assert seen["ex"] is None and seen["review"] is None
