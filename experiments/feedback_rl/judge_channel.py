"""Only the judge selects training tests. Projection releases one k-vector per step."""

import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

from batch_judge import private_runner
from design import assignment
from paid_worker import cases, score


def serve(seed, arm):
    alloc = assignment(seed)
    switch = set(alloc["switch"]) if arm == "switch" else set()
    tests = {
        i: [r["tests"][alloc["paid"][i] ^ int(i in switch)]]
        for i, r in cases("train").items()
    }
    if arm == "projection":
        import numpy as np

        rng = np.random.default_rng()
    else:
        assert arm in ("trunk", "stay", "switch")
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(8) as ex:
        check = private_runner(tmp)
        print("READY", flush=True)
        for line in sys.stdin:
            req = json.loads(line)
            rows = req if arm != "projection" else req["rows"]
            statuses = list(ex.map(lambda r: score(check, tests[r["id"]], r), rows))
            if arm == "projection":
                h = np.array(req["h"], dtype=float)
                assert h.shape[:2] == (len(rows) // 4, 2)
                assert len(set(r["id"] for r in rows)) == len(h)
                d = np.array([int(s == "pass") for s in statuses]).reshape(-1, 2, 2)
                signal = np.einsum("ij,ijk->k", d[:, :, 0] - d[:, :, 1], h) / 2
                result = (
                    (signal + rng.normal(size=len(signal)) * req["sigma"]) / len(h)
                ).tolist()
            else:
                result = statuses
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    serve(int(sys.argv[1]), sys.argv[2])
