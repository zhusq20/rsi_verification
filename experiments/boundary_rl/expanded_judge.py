"""Grade separately from the policy processes, one restricted interpreter per input."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys, json, time, tempfile

from batch_judge import private_runner
from paid_worker import extract
from expanded import DEST, K, MODELS, jobs, check, dataset
from pairs import read, save, sha
from speed_audit import CODES


def run(stage, gpu):
    qs = dataset()
    files = list(jobs(qs, stage, gpu))
    items = sha(DEST / "items.json")
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(10) as pool:
        judge = private_runner(tmp)
        pending = []
        last = time.monotonic()
        while files or pending:
            if pending and all(f.done() for f in pending[0][2]):
                path, digest, calls = pending.pop(0)
                scores = "".join(CODES[f.result()] for f in calls)
                save(
                    path.with_suffix(".audit.json"),
                    dict(items=items, source=digest, scores=scores),
                )
                print("GRADED", path.name, len(scores), flush=True)
                last = time.monotonic()
            elif files and len(pending) < 3 and files[0][0].exists():
                path, batch, start = files.pop(0)
                dest = path.with_suffix(".audit.json")
                if dest.exists():
                    v = json.loads(dest.read_text())
                    assert v["items"] == items and v["source"] == sha(path)
                    continue
                rows = read(path)
                check(rows, batch, start)
                calls = []
                for i, r in enumerate(rows):
                    code = extract(r)
                    for t in batch[i // K]["tests"]:
                        calls.append(
                            pool.submit(judge, code, t)
                            if code
                            else pool.submit(str, "invalid")
                        )
                pending.append((path, sha(path), calls))
            else:
                if time.monotonic() - last > 1500:
                    raise TimeoutError("no new samples")
                time.sleep(0.2)
    print("ALL GRADED", gpu, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
