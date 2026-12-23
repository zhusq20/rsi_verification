"""Count errors per vote while separating incomplete outputs from math errors."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from core import last_box, summary
from slime.utils.types import Sample


def breakdown(rows):
    answers = [
        Sample(
            response=r["response"],
            metadata=r,
            status=Sample.Status(r["status"]),
            reward=r["reward"],
        )
        for r in rows
    ]
    complete = [
        a
        for a in answers
        if a.status == Sample.Status.COMPLETED and last_box(a.response) is not None
    ]
    return {
        "all": summary(answers),
        "completed_boxed": summary(complete) if complete else None,
    }


def audit(out):
    groups = defaultdict(list)
    for line in (out / "traces.jsonl").read_text().splitlines():
        row = json.loads(line)
        groups[row["stage"]].append(row)
        if row["stage"].startswith("train_"):
            groups["train_total"].append(row)
    result = {name: breakdown(rows) for name, rows in groups.items()}
    reload_path = out / "reload.json"
    if reload_path.exists():
        panel = json.loads(reload_path.read_text())["verifier"]["fixed_answers"]
        initial = {r["question_id"]: r for r in groups["initial"]}
        assert len(initial) == len(panel) == len({p["id"] for p in panel})
        for state in ("initial", "final"):
            fixed = []
            for p in panel:
                r = initial[p["id"]]
                assert r["truth"] == p["correct"]
                fixed.append(
                    dict(r, decisions=[p[state]], reward=float(p[state] is True))
                )
            result["fixed_" + state] = breakdown(fixed)
    (out / "diagnostics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    print(audit(parser.parse_args().output).get("train_total"))
