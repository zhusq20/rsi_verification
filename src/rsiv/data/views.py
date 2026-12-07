"""Build the on-disk views directory read by the vendored VerifierBench executor.

Layout mirrors third_party/verifierbench/runtime/scripts/prepare_views.py.
"""
from __future__ import annotations

import json
from pathlib import Path

from rsiv.data.candidates import Candidate
from rsiv.data.vb_dataset import Task

SMOKE_CANDIDATE_ID = "synthetic-cli-smoke-no-label"
_FORM = "ast"


def _write_task(out: Path, t: Task) -> None:
    d = out / "public" / t.task_id
    (d / "candidates").mkdir(parents=True)
    (d / "task_spec.public.json").write_bytes(t.spec_raw)


def _id_map(tasks: list[Task]) -> dict:
    return {t.task_id: {"task_id": t.source_task_id, "benchmark": t.benchmark, "form": _FORM} for t in tasks}


def _write_private(out: Path, ids: dict, labels: list[dict]) -> None:
    (out / "private/id_map.json").write_text(json.dumps(ids, ensure_ascii=False, indent=2))
    (out / "private/labels.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in labels)
    )


def build_views(out: Path, tasks: list[Task], cands: list[Candidate]) -> Path:
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"views dir already exists: {out}")
    (out / "private").mkdir(parents=True)
    ids = _id_map(tasks)
    for t in tasks:
        _write_task(out, t)
    labels = []
    for c in cands:
        if c.task_id not in ids:
            raise ValueError(f"candidate {c.candidate_id} has unknown task {c.task_id}")
        (out / "public" / c.task_id / "candidates" / f"{c.candidate_id}.json").write_bytes(c.view_raw)
        labels.append({
            "task_handle": c.task_id, "candidate_handle": c.candidate_id, "truth": c.label,
            "klass": c.candidate_class, "benchmark": c.benchmark, "form": _FORM, "split": "full",
        })
    _write_private(out, ids, labels)
    return out


def build_smoke_views(out: Path, task: Task) -> Path:
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"views dir already exists: {out}")
    (out / "private").mkdir(parents=True)
    _write_task(out, task)
    cand = {
        "schema_version": "1.0", "task_id": task.task_id, "candidate_id": SMOKE_CANDIDATE_ID,
        "verifier_form": "tool_call_ast", "payload": {"parsed": [], "raw": ""},
    }
    (out / "public" / task.task_id / "candidates" / f"{SMOKE_CANDIDATE_ID}.json").write_text(
        json.dumps(cand, ensure_ascii=False)
    )
    _write_private(out, _id_map([task]), [])
    return out
