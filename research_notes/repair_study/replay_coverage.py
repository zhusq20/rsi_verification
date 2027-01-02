"""Count potential replay targets on the fixed P0 A trajectory. No execution."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARM = ROOT / "runs/full_rl/p0-codecontests-01/A"
REFERENCE = ROOT / "experiments/p0_codecontests/four_way/training.csv"


def groups(step):
    with (ARM / f"batch-{step}.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == 128
    for index in range(0, len(rows), 4):
        group = rows[index : index + 4]
        key = group[0]["id"], group[0]["show"]
        for slot, row in enumerate(group):
            assert (row["id"], row["show"], row["slot"]) == (*key, slot)
            assert len(row["tests"]) == 2
            assert row["reward"] == (row["tests"][0] == "pass")
        shown = sum(row["reward"] for row in group)
        both = sum(row["tests"] == ["pass", "pass"] for row in group)
        yield key, shown, both


def main():
    # Freeze the lookup before observing any group in the diagnostic window.
    history = set()
    for step in range(201, 301):
        for key, _, both in groups(step):
            if both:
                history.add(key)
    tasks = {task for task, _ in history}
    counts = Counter()
    for step in range(301, 401):
        for key, shown, both in groups(step):
            counts["groups"] += 1
            if shown == 4:
                counts["all_shown"] += 1
                if both == 0:
                    counts["all_shown_none_both"] += 1
                    counts["same_task"] += key[0] in tasks
                    counts["same_prompt"] += key in history
                elif both < 4:
                    counts["recoverable"] += 1
                else:
                    counts["all_both"] += 1
    with REFERENCE.open() as stream:
        windows = [
            r
            for r in csv.DictReader(stream)
            if r["arm"] == "A" and int(r["start"]) >= 301
        ]
    for name in ("groups", "all_shown", "all_shown_none_both", "recoverable"):
        assert counts[name] == sum(int(r[name]) for r in windows)
    out = csv.writer(sys.stdout, lineterminator="\n")
    fields = [
        "groups",
        "all_shown",
        "all_both",
        "recoverable",
        "all_shown_none_both",
        "same_task",
        "same_prompt",
    ]
    out.writerow(["arm", "history", "window", *fields])
    out.writerow(["A", "201-300", "301-400", *(counts[k] for k in fields)])


if __name__ == "__main__":
    main()
