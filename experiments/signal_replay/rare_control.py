"""Feasibility check for timing and I/O, separate from every policy and judge."""

from pathlib import Path
import tempfile
import os
import time

from batch_judge import private_runner
from selection import read, save, sha
from diagnostics import table
from rare_inputs import cases
from rare_check import HERE, DEST, digest_text

CONTROLS = Path(__file__).parent / "scale_checks"


def controls():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    plan = read(DEST / "plan.json")
    assert (
        sha(HERE / "rare_inputs.py") == plan["cases"]
        and sha(DEST / "new.csv") == plan["added"]
    )
    inputs = cases()
    meta = {(r["id"], r["name"]): r for r in table(DEST / "new.csv")}
    assert len(meta) == 23
    marks = {}
    log = []
    with tempfile.TemporaryDirectory() as tmp:
        run = private_runner(tmp)
        for k, tests in inputs.items():
            f = CONTROLS / (k + ".py")
            marks[f.name] = sha(f)
            code = f.read_text()
            for name, x, y in tests:
                r = meta.pop((k, name))
                assert digest_text(x) == r["input"] and digest_text(y) == r["answer"]
                values = []
                for _ in range(2):
                    start = time.perf_counter()
                    result = run(code, (x, y))
                    values.append(result)
                    print(
                        k,
                        name,
                        result,
                        round(time.perf_counter() - start, 3),
                        flush=True,
                    )
                log.append(dict(id=k, name=name, outcomes=values))
    assert not meta
    save(
        DEST / "control.json",
        dict(plan=sha(DEST / "plan.json"), controls=marks, checks=log),
        freeze=True,
    )
    assert all(t["outcomes"] == ["pass", "pass"] for t in log)


if __name__ == "__main__":
    controls()
