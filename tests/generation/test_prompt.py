import hashlib
import json
from collections import defaultdict

import pytest

from rsiv.data.vb_dataset import Task
from rsiv.generation.prompt import (CONTRACT_AST, PROMPT_TEMPLATE_SHA, REPAIR_TEMPLATE,
                                    build_generation_messages, build_repair_messages)
from rsiv.paths import REPO

SPEC = {"tools": [{"name": "get_weather"}], "problem_statement": "Call get_weather for Zürich."}
RAW = json.dumps(SPEC).encode()
TASK = Task("t-1", "src-1", "BFCL v4", "tool_call", RAW, hashlib.sha256(RAW).hexdigest())


def groupby(items, attr):
    out = defaultdict(list)
    for it in items:
        out[getattr(it, attr)].append(it)
    return out


@pytest.mark.needs_data
def test_no_candidate_leak(tasks, cands):
    by_task = groupby(cands, "task_id")
    for t in tasks:
        assert by_task[t.task_id]
        text = build_generation_messages(t)[0]["content"]
        spec = t.spec_raw.decode()
        for c in by_task[t.task_id]:
            assert c.candidate_id not in text
            raw = json.loads(c.view_raw)["payload"]["raw"]
            if len(raw) >= 12 and raw not in spec:
                assert raw not in text


@pytest.mark.needs_data
def test_single_user_message(tasks):
    assert [m["role"] for m in build_generation_messages(tasks[0])] == ["user"]


def test_generation_package_never_imports_evaluator_side():
    files = sorted((REPO / "src/rsiv/generation").glob("*.py"))
    assert {p.name for p in files} >= {"__init__.py", "prompt.py", "extract.py", "run.py"}
    src = "".join(p.read_text() for p in files)
    for banned in ("rsiv.data.candidates", "build_views", "labels.jsonl", "load_candidates"):
        assert banned not in src


def test_generation_message_is_contract_then_rendered_spec():
    rendered = json.dumps(SPEC, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    assert build_generation_messages(TASK) == [
        {"role": "user", "content": CONTRACT_AST + "\n\nTASK_SPEC:\n" + rendered}]


def test_repair_messages_append_response_and_error():
    first = build_generation_messages(TASK)
    before = json.loads(json.dumps(first))
    err = "NONZERO_EXIT: KeyError: {'calls'}"
    msgs = build_repair_messages(first, "```python\nx = 1\n```", err)
    assert first == before
    assert msgs == first + [
        {"role": "assistant", "content": "```python\nx = 1\n```"},
        {"role": "user", "content": REPAIR_TEMPLATE.replace("{error}", err)},
    ]
    assert err in msgs[-1]["content"] and "{error}" not in msgs[-1]["content"]


def test_prompt_template_sha():
    joined = (CONTRACT_AST + "\x00" + REPAIR_TEMPLATE).encode("utf-8")
    assert PROMPT_TEMPLATE_SHA == hashlib.sha256(joined).hexdigest()
