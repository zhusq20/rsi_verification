"""Parallelize only the two unconditional first probes per question."""

import sys
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from experiments.hidden_confirm import verifier as base
from decide import decide, permutations
from study import BATCH, DRAWS, file


def grade(req, pool, check, executor):
    rows = req["rows"]
    assert len(rows) == BATCH * DRAWS and len({r["id"] for r in rows}) == BATCH
    assert all(r["id"] == rows[i // 4 * 4]["id"] for i, r in enumerate(rows))
    codes = [base.extract(r) for r in rows]
    order, tests, _ = permutations(req["seed"], req["step"])

    def run(i, j):
        return base.STATUS[check(codes[i], pool[rows[i]["id"]][j])] if codes[i] else "I"

    jobs = {
        (i, j): executor.submit(run, i, j)
        for g in range(BATCH)
        for i in [4 * g + a for a in order[g][:2]]
        for j in tests[g][:1]
    }
    status = []

    def query(i, j):
        job = jobs.pop((i, j), None)
        value = job.result() if job is not None else run(i, j)
        status.append(value)
        return value == "1"

    result = decide(req["arm"], req["seed"], req["step"], query, req["target"])
    assert not jobs and len(status) == result["calls"] <= 128
    result.update(valid=list(map(bool, codes)), status="".join(status))
    return result


def main():
    pool = file("paid.json")
    assert all(len(ts) == 8 for ts in pool.values())
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(6) as ex:
        check = base.private_runner(tmp)
        print("READY", flush=True)
        for line in sys.stdin:
            print(json.dumps(grade(json.loads(line), pool, check, ex)), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "paid":
        main()
    else:
        assert sys.argv[1] in ("dev", "audit")
        base.main(sys.argv[1])
