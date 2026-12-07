"""Deterministic benchmark-stratified dev/test split and stage task selection."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from rsiv.data.vb_dataset import Task
from rsiv.paths import REPO

SPLIT_PATH = REPO / "configs/split_exp_a.json"
_PILOT_PER_BENCHMARK = 5


def _order(tasks: list[Task], seed: int) -> list[Task]:
    return sorted(
        tasks,
        key=lambda t: (hashlib.sha256(f"{seed}:{t.task_id}".encode()).hexdigest(), t.task_id),
    )


def make_split(tasks: list[Task], seed: int, n_dev: int) -> dict[str, str]:
    by_bench: dict[str, list[Task]] = defaultdict(list)
    for t in tasks:
        by_bench[t.benchmark].append(t)
    total = len(tasks)
    quotas = {b: n_dev * len(ts) // total for b, ts in by_bench.items()}
    # largest remainder; ties broken by benchmark name for determinism
    rem = sorted(by_bench, key=lambda b: (-(n_dev * len(by_bench[b]) % total), b))
    for b in rem[: n_dev - sum(quotas.values())]:
        quotas[b] += 1
    out: dict[str, str] = {}
    for b, ts in by_bench.items():
        for i, t in enumerate(_order(ts, seed)):
            out[t.task_id] = "dev" if i < quotas[b] else "test"
    return dict(sorted(out.items()))


def load_split(path: Path = SPLIT_PATH) -> dict[str, str]:
    return json.loads(Path(path).read_text())


def stage_tasks(stage: str, cfg: dict, tasks: list[Task], split: dict[str, str]) -> list[Task]:
    if stage not in cfg["stages"]:
        raise KeyError(f"unknown stage: {stage!r}")
    spec = cfg["stages"][stage]
    ordered = _order([t for t in tasks if split[t.task_id] == spec["split"]], cfg["seed"])
    if stage == "pilot":
        seen: dict[str, int] = defaultdict(int)
        picked = []
        for t in ordered:
            if seen[t.benchmark] < _PILOT_PER_BENCHMARK:
                seen[t.benchmark] += 1
                picked.append(t)
        ordered = picked
    return ordered[: spec["n_tasks"]]
