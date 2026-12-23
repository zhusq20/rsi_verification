"""Assemble the original eight shards, keeping only 3–7 of 10 votes."""

from collections import Counter
from pathlib import Path
import json
import os
import sys

import pyarrow as pa
import pyarrow.parquet as pq


def collect(name):
    root = Path(os.environ["STORAGE_PATH"]) / "generated_question"
    rows, generated, eligible, voted = [], 0, 0, 0
    hist = Counter()
    for i in range(8):
        raw = json.loads((root / f"{name}_{i}.json").read_text())
        votes = json.loads((root / f"{name}_{i}_results.json").read_text())
        assert len(raw) == 1000
        generated += len(raw)
        candidates = [r["question"] for r in raw if r["score"] == 0]
        eligible += len(candidates)
        assert len(votes) <= len(candidates)
        asked = Counter(candidates)
        assert not (Counter(r["question"] for r in votes) - asked)
        for r in votes:
            voted += 1
            assert len(r["results"]) <= 10 and r["votes"] / 10 == r["score"]
            hist[r["votes"]] += 1
            if r["upstream_excluded"] or r["answer"] in ("", "None"):
                continue
            if 3 <= r["votes"] <= 7:
                rows.append(
                    dict(problem=r["question"], answer=r["answer"], score=r["score"])
                )
    report = dict(
        round=name,
        generated=generated,
        parsed=eligible,
        answers_sampled=eligible * 10,
        scored=voted,
        top_votes=dict(sorted(hist.items())),
        kept=len(rows),
        distinct=len({row["problem"] for row in rows}),
    )
    print(json.dumps(report))
    assert generated == 8000 and len(rows) >= 512, report
    pq.write_table(pa.Table.from_pylist(rows), root / f"{name}.parquet")
    (root / f"{name}.selection.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    collect(sys.argv[1])
