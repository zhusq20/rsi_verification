"""Count questions at each selection stage. A vote is not a correctness label."""

import json
import sys
from pathlib import Path

import pyarrow.parquet as pq


def audit(folder, name):
    raw = json.loads((folder / f"{name}_0.json").read_text())
    voted = json.loads((folder / f"{name}_0_results.json").read_text())
    retained = pq.read_table(folder / f"{name}.parquet").to_pylist()
    expected = [{"problem": r["question"], "answer": r["answer"], "score": r["score"]}
                for r in voted if 0.3 <= r["score"] <= 0.8 and r["answer"] not in ("", "None")]
    if expected != retained:
        raise ValueError("Local Parquet differs from upstream's selection rule.")
    return {
        "generated": len(raw),
        "parsed": sum(r["score"] == 0 for r in raw),
        "graded": len(voted),
        "retained": len(retained),
        "unique_question_strings_retained": len({r["problem"] for r in retained}),
        "retained_without_strict_majority": sum(r["score"] <= 0.5 for r in retained),
        "graded_with_missing_answer_as_top_vote": sum(r["answer"] == "None" for r in voted),
    }


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]), sys.argv[2]), indent=2))
