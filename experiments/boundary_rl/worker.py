"""Isolated execution. The training judge only loads a single example per question."""

import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from batch_judge import private_runner
from paid_worker import score
from pairs import ARMS, load


def main(mode):
    if mode in ARMS:
        tests = {q["id"]: [q["tests"][ARMS.index(mode)]] for q in load("train")}
    else:
        assert mode == "audit"
        tests = {q["id"]: q["tests"] for part in ("train", "eval") for q in load(part)}
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(8) as ex:
        check = private_runner(tmp)
        print("READY", flush=True)
        for line in sys.stdin:
            rows = json.loads(line)

            def judge(r):
                ts = tests[r["id"]]
                if mode == "audit":
                    return [score(check, [t], r) for t in ts]
                return score(check, ts, r)

            print(json.dumps(list(ex.map(judge, rows))), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
