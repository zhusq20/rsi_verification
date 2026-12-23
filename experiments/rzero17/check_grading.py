"""Check the local scorers on reference answers in the expected format."""

import json
import multiprocessing as mp
import os
from pathlib import Path

from grade import SETS, extract_boxed_content, score


def check():
    with mp.get_context("fork").Pool(12) as pool:
        result = {}
        for task, data in SETS.items():
            inputs = []
            for idx, example in enumerate(data):
                answer = example["answer"]
                if task == "math":
                    answer = extract_boxed_content(answer)
                assert answer and answer != "None", (task, idx)
                inputs.append(
                    dict(task=task, id=idx, response=r"\boxed{" + answer + "}")
                )
            rows = pool.map(score, inputs, chunksize=8)
            result[task] = dict(items=len(rows))
            for name in ("mathruler", "upstream_local"):
                result[task][name] = [r["id"] for r in rows if not r[name]]
            print(
                task,
                len(rows),
                len(result[task]["mathruler"]),
                len(result[task]["upstream_local"]),
            )
    path = Path(os.environ["ARCHIVE"]) / "provenance" / "reference_rejections.json"
    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    check()
