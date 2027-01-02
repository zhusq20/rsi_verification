"""Regrade committed samples on CPU. No signal is sent back to the policy."""

import sys
import time
from game import OUT, ARMS, STEPS, lines, read, save
from grade import grade, start


def main(arms):
    assert arms and set(arms) <= set(ARMS)
    jobs = [
        (a, s) for s in range(1, STEPS + 1) for a in arms if a not in "PR" or s > 96
    ]
    p = start("eval")
    try:
        while jobs:
            waiting = []
            for a, s in jobs:
                folder = OUT / a
                if not (folder / f"step-{s}.json").exists():
                    waiting.append((a, s))
                    continue
                path = folder / f"audit-{s}.json"
                if path.exists():
                    scores = read(path)
                else:
                    rows = lines(folder / f"batch-{s}.jsonl")
                    grade(p, rows)
                    scores = [r["scores"] for r in rows]
                    save(path, scores)
                assert len(scores) == 48 and all(len(v) == 8 for v in scores)
                print(time.ctime(), a, s, flush=True)
            if len(waiting) == len(jobs):
                time.sleep(10)
            jobs = waiting
    finally:
        p.stdin.close()
        assert p.wait(timeout=60) == 0


if __name__ == "__main__":
    main(sys.argv[1])
