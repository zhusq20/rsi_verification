"""Sequential paid queries in the existing isolated runner; no speculative calls."""

import sys
import tempfile
import json
from concurrent.futures import ThreadPoolExecutor
from experiments.hidden_confirm.verifier import (
    STATUS,
    private_runner,
    extract,
    score_masks,
    main,
)
from decide import decide
from study import file, BATCH, DRAWS


def grade(req, pool, check):
    rows = req["rows"]
    assert len(rows) == BATCH * DRAWS and len({r["id"] for r in rows}) == BATCH
    assert all(r["id"] == rows[i // DRAWS * DRAWS]["id"] for i, r in enumerate(rows))
    codes = [extract(r) for r in rows]
    status = []

    def query(i, j):
        value = STATUS[check(codes[i], pool[rows[i]["id"]][j])] if codes[i] else "I"
        status.append(value)
        return value == "1"

    result = decide(req["arm"], req["seed"], req["step"], query, req["target"])
    result.update(valid=list(map(bool, codes)), status="".join(status))
    return result


def serve(mode):
    if mode in ("audit", "dev"):
        return main(mode)
    assert mode in ("paid", "retest")
    pool = file("paid.json")
    assert all(len(t) == 8 for t in pool.values())
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(6) as ex:
        check = private_runner(tmp)
        print("READY", flush=True)
        for line in sys.stdin:
            req = json.loads(line)
            result = (
                grade(req, pool, check)
                if mode == "paid"
                else score_masks(req, pool, check, ex)
            )
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    serve(sys.argv[1])
