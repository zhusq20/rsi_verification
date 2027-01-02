"""Check each sampled solution against four disjoint official inputs, if available."""

import random
import sys
import tempfile
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from calibrate import EXTRA, SHARDS, jobs
from pairs import ROOT, load, read, save, sha


def choose(source, split="train"):
    from codeforces_pairs import questions

    assert split in ("train", "eval")
    by_id = {q["cf_id"]: q for q in load(split)}
    extra = {}
    for src in questions(source):
        q = by_id.get(src["id"])
        if not q:
            continue
        seen = {tuple(x.split()) for x, y in q["tests"]}
        available = []
        for i, case in enumerate(src["official_tests"]):
            x = case["input"].replace("\r\n", "\n").strip()
            y = case["output"].strip()
            key = tuple(x.split())
            if key not in seen:
                available.append([i, x, y])
                seen.add(key)
        if len(available) >= 4:
            extra[q["id"]] = random.Random("audit-v1-" + q["id"]).sample(available, 4)
    print("With four more cases", len(extra))
    save(
        ROOT / "difficulty" / ("extra.json" if split == "train" else "eval-extra.json"),
        extra,
    )


def verify():
    import json
    from batch_judge import private_runner
    from paid_worker import score

    extra = json.loads(EXTRA.read_text())
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(28) as pool:
        check = private_runner(tmp)

        def run(r):
            # Only the overall result matters. Stop at the first failed input.
            tests = extra.get(r["id"])
            if tests is None:
                return None
            return all(score(check, [(x, y)], r) == "pass" for _, x, y in tests)

        todo = [p for rank in range(SHARDS) for p, _, _ in jobs(rank)]
        deadline = time.monotonic() + 1200
        while todo:
            assert time.monotonic() < deadline
            for path in todo.copy():
                if not path.exists():
                    continue
                dest = path.with_suffix(".extra.json")
                if not dest.exists():
                    rows = read(path)
                    save(
                        dest,
                        dict(
                            base=sha(path),
                            cases=sha(EXTRA),
                            ok=list(pool.map(run, rows)),
                        ),
                    )
                    print(dest.name, flush=True)
                todo.remove(path)
            if todo:
                time.sleep(1)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        choose(Path(sys.argv[1]), *sys.argv[2:])
    else:
        verify()
