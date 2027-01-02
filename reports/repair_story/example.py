"""Extract a selected example and count two-sided switches in all 293 tasks."""

import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TABLE = ROOT / "experiments/repair_replication/results/by_task_p0.csv"
CASE = "cf-1792-F2"

with TABLE.open() as f:
    tasks = list(csv.DictReader(f))

# explicit is the mean of two binary indicators, one per display.
out = {"case": CASE, "both_displays_explicit": {}, "programs": []}
for s in (42, 142, 242):
    counts = {}
    for arm in ("WS", "Skip-S", "SS"):
        rows = [r for r in tasks if r["seed"] == str(s) and r["arm"] == arm]
        assert len(rows) == len({r["id"] for r in rows}) == 293
        counts[arm] = sum(float(r["explicit"]) == 1 for r in rows)
    out["both_displays_explicit"][s] = counts
for s in (142, 242):
    root = ROOT / f"runs/full_rl/p0-codecontests-replay-repair02-s{s}"
    folder = root / "eval/p0_WS"
    raw = (folder / "results.jsonl").read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == json.loads((folder / "summary.json").read_bytes())["digest"]
    )
    for i in (0, 1):
        key = f"{CASE}-{i}"

        def record(lines):
            return next(r for r in map(json.loads, lines) if r["id"] == key)

        with (root / "p0-prompts.jsonl").open() as f:
            q = record(f)
        r = record(raw.splitlines())
        assert r["tests"] == ["pass", "pass"] + ["wrong"] * 8
        out["programs"].append(
            dict(
                seed=s,
                arm="WS",
                id=key,
                examples=q["prompt"].rsplit("Examples", 1)[1].strip(),
                response=r["response"],
                tests=r["tests"],
            )
        )
print(json.dumps(out, indent=2, ensure_ascii=False))
