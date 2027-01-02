"""Restartable double execution of hash-matched programs in an isolated CPU judge."""

from concurrent.futures import ThreadPoolExecutor
import os
import tempfile

from batch_judge import private_runner
from diagnostics import table, write_csv
from extended_checks import digest
from selection import read, save, sha


def audit_subset(destination, cache, phase, programs, spec, worker, nworkers, repeat):
    """Independent sandboxes per test with deterministic chunk membership on retry."""
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    target = destination / f"{phase}{'-repeat' if repeat else ''}.csv"
    folder = cache / target.stem
    hashes = sorted(programs)
    plan = digest([sha(destination / "audit-plan.json"), phase, spec, hashes])
    save(folder / "plan.json", dict(plan=plan, n=len(hashes)), freeze=True)
    batch_size = 250 if phase == "original" else 50
    rows = []
    if not target.is_file():
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(nworkers) as pool:
            check = private_runner(tmp)

            def one(h):
                task, source = programs[h]
                assert digest([task, source]) == h
                return dict(program=h, id=task, **worker(check, task, source))

            pending = {}
            for i in range(0, len(hashes), batch_size):
                if not (folder / f"batch-{i}.json").is_file():
                    for h in hashes[i : i + batch_size]:
                        pending[h] = pool.submit(one, h)
            for i in range(0, len(hashes), batch_size):
                path = folder / f"batch-{i}.json"
                ids = hashes[i : i + batch_size]
                if not path.exists():
                    save(path, [pending[h].result() for h in ids], freeze=True)
                group = read(path)
                assert [r["program"] for r in group] == ids
                rows.extend(group)
                print(phase, int(repeat), len(rows), "/", len(hashes), flush=True)
        write_csv(target, rows, freeze=True)
    loaded = table(target)
    assert [r["program"] for r in loaded] == hashes
    return loaded
