"""Load VerifierBench candidates (code-change views with PASS/FAIL labels)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    task_id: str
    benchmark: str
    label: str
    candidate_class: str
    view_raw: bytes
    view_sha256: str


def load_candidates(hf_dir: Path, task_type: str = "tool_call") -> list[Candidate]:
    df = pd.read_parquet(Path(hf_dir) / "data" / "candidates.parquet")
    df = df[df["task_type"] == task_type]
    cands = [
        Candidate(
            candidate_id=r.candidate_id,
            task_id=r.task_id,
            benchmark=r.benchmark,
            label=r.label,
            candidate_class=r.candidate_class,
            view_raw=r.candidate_view_json.encode("utf-8"),
            view_sha256=r.candidate_view_sha256,
        )
        for r in df.itertuples(index=False)
    ]
    return sorted(cands, key=lambda c: c.candidate_id)
