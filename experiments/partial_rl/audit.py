"""Audit only answers already used for updates. No feedback to the trainer."""

import json
import sys
import time
from design import OUT, STEPS, load, save, read, apply, schedule, SUPPORTED
from grade import grade, start


def audit(arms):
    assert all(a in SUPPORTED for a in arms)
    sets = schedule(load("train"))
    p = start("eval")
    try:
        for j in range(1, STEPS + 1):
            for arm in arms:
                root = OUT / arm
                out = root / f"audit-{j}.json"
                if out.exists():
                    continue
                while not (root / f"step-{j}.json").is_file():
                    time.sleep(10)
                rows = [
                    json.loads(line)
                    for line in (root / f"batch-{j}.jsonl").read_text().splitlines()
                ]
                assert [(r["id"], r["slot"]) for r in rows] == [
                    (q["id"], t) for q in sets[j - 1] for t in range(4)
                ]
                old = [(r["reward"], r["adv"]) for r in rows]
                assert apply(rows, arm, j) == read(root / f"step-{j}.json")["groups"]
                assert old == [(r["reward"], r["adv"]) for r in rows]
                original = [r["scores"] for r in rows]
                grade(p, rows)
                vals = [r["scores"] for r in rows]
                assert all(len(v) == 8 for v in vals)
                changes = sum(
                    [x == "P" for x in a] != [x == "P" for x in b[:4]]
                    for a, b in zip(original, vals)
                )
                save(out, dict(scores=vals, changed=changes, step=j))
                print(arm, j, changes, flush=True)
    finally:
        p.stdin.close()
        p.wait(timeout=120)


if __name__ == "__main__":
    audit(sys.argv[1])
