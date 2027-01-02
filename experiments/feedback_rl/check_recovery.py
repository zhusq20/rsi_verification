"""Exercise checkpoint claims entirely in a private temporary directory."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import evaluate
import p1
from rollout import write


def check():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with (
            patch.object(evaluate, "LOCAL", root),
            patch.object(evaluate, "ROOT", root),
            patch.object(p1, "ROOT", root),
        ):
            a = evaluate.claim()
            b = evaluate.claim()
            assert a[0] != b[0] and evaluate.claim() is None
            a[-1].close()
            resumed = evaluate.claim()
            assert resumed[:3] == a[:3]
            path = resumed[1] / "evaluation" / "eval-0.jsonl"
            batch = [{"id": "example"}]
            assert not evaluate.committed(path, batch, 7)
            rows = [
                dict(id="example", slot=i, seed=7 + i, mask="01" * 5) for i in range(16)
            ]
            write(path, rows)
            assert evaluate.committed(path, batch, 7)
            write(path, rows[:-1])
            try:
                evaluate.committed(path, batch, 7)
            except AssertionError:
                pass
            else:
                raise RuntimeError("partial file accepted")
            (path.parent / "complete.json").write_text("{}")
            resumed[-1].close()
            assert evaluate.claim() is None
            b[-1].close()
    print("PASS exclusive claims, interrupted claim recovery, shard validation")


if __name__ == "__main__":
    check()
