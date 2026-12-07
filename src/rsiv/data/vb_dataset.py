"""Fetch, verify and load the pinned VerifierBench dataset."""
from __future__ import annotations

import hashlib
import json
import os
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

import httpx
import pandas as pd

from rsiv import paths

LOCK_PATH = paths.VENDOR_ROOT / "dataset-lock.json"
_EXTRA_FILES = ("LICENSE.md", "USAGE.md")


class DatasetIntegrityError(Exception):
    pass


def _lock() -> dict:
    return json.loads(LOCK_PATH.read_text())


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_dataset(hf_dir: Path) -> None:
    """Check size and sha256 of every lock-listed file present under hf_dir."""
    hf_dir = Path(hf_dir)
    for entry in _lock()["files"]:
        p = hf_dir / entry["path"]
        if not p.is_file():
            continue
        if p.stat().st_size != entry["size"]:
            raise DatasetIntegrityError(f"size mismatch: {entry['path']}")
        if _sha256(p) != entry["sha256"]:
            raise DatasetIntegrityError(f"sha256 mismatch: {entry['path']}")


def fetch_dataset(dest: Path | None = None) -> Path:
    dest = Path(dest) if dest is not None else paths.DATA_DIR / "hf"
    lock = _lock()
    base = f"https://huggingface.co/datasets/{lock['repo_id']}/resolve/{lock['revision']}/"
    wanted = [
        e for e in lock["files"]
        if e["path"].startswith("data/") or e["path"] in _EXTRA_FILES
    ]
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        for e in wanted:
            target = dest / e["path"]
            if target.is_file() and target.stat().st_size == e["size"] and _sha256(target) == e["sha256"]:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".part")
            with client.stream("GET", base + urllib.parse.quote(e["path"], safe="/")) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_bytes():
                        f.write(chunk)
            os.replace(tmp, target)
    verify_dataset(dest)
    return dest


@dataclass(frozen=True)
class Task:
    task_id: str
    source_task_id: str
    benchmark: str
    task_type: str
    spec_raw: bytes
    spec_sha256: str


def load_tasks(hf_dir: Path, task_type: str = "tool_call") -> list[Task]:
    df = pd.read_parquet(Path(hf_dir) / "data" / "tasks.parquet")
    df = df[df["task_type"] == task_type]
    tasks = [
        Task(
            task_id=r.task_id,
            source_task_id=r.source_task_id,
            benchmark=r.benchmark,
            task_type=r.task_type,
            spec_raw=r.task_spec_json.encode("utf-8"),
            spec_sha256=r.task_spec_sha256,
        )
        for r in df.itertuples(index=False)
    ]
    return sorted(tasks, key=lambda t: t.task_id)
