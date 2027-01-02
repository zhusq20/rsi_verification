"""Smoke test on the fixed 60 training questions. No optimization or held-out draws."""

from collections import Counter
import os
import subprocess
from pathlib import Path

from frozen import audit, check
from pairs import ROOT, load, save
from sample import sample
from slime_hidden import SlimePolicy


def main():
    train = load("train")
    assert len(train) == 60 and all(q["source"] == "open-r1/codeforces" for q in train)
    dest = ROOT / "base-probe"
    dest.mkdir(exist_ok=False)
    policy = SlimePolicy(0, 16)
    results = Counter()
    program = str(Path(__file__).with_name("worker.py"))
    try:
        with subprocess.Popen(
            [os.environ["JUDGE_PY"], program, "audit"],
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as worker:
            assert worker.stdout.readline().strip() == "READY"
            for i in range(0, len(train), 16):
                qs = [
                    dict(id=q["id"], prompt=q["prompt"], examples=[])
                    for q in train[i : i + 16]
                ]
                start = 91700000 + 4 * i
                rows = sample(policy, qs, 4, start)
                check(rows, qs, 4, start)
                audit(worker, dest / f"probe-{i}.jsonl", rows)
                for j in range(0, len(rows), 4):
                    group = [
                        tuple(t == "pass" for t in r["statuses"])
                        for r in rows[j : j + 4]
                    ]
                    results["questions"] += 1
                    for k, label in enumerate(("regular", "boundary")):
                        count = sum(r[k] for r in group)
                        results[label + "_mixed"] += int(0 < count < 4)
                        results[label + "_pass"] += count
                    results["changed"] += sum(r[0] != r[1] for r in group)
                    results["passed_all"] += sum(all(r) for r in group)
            worker.stdin.close()
            assert worker.wait(timeout=60) == 0
        print(results)
        save(dest / "summary.json", dict(results))
    finally:
        policy.engine.shutdown()


if __name__ == "__main__":
    main()
