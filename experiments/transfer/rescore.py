"""Keep the visible prompt and code fixed and change only the test that earns the reward."""

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from data import tasks, OUT, read, N, save
from judge import classify

rank = int(sys.argv[1])
pool = tasks()[rank::8]
cases = {q["id"]: q["tests"] for q in pool}
d = OUT / "public200"
d.mkdir(exist_ok=True)
with ThreadPoolExecutor(4) as ex:
    for start in range(0, len(pool), 8):
        p = OUT / "visible200" / f"gen-{rank}-{start}.jsonl"
        dest = d / f"judge-{rank}-{start}.json"
        if dest.exists():
            continue
        for attempt in range(2700):
            if p.exists():
                break
            time.sleep(1)
        rows = read(p)
        assert len(rows) == N * len(pool[start : start + 8])
        save(dest, list(ex.map(lambda r: classify(cases[r["id"]], r, 2), rows)))
        print("RESCORED", rank, start, len(rows))
    save(d / f"graded-{rank}.json", dict(tasks=len(pool)))
