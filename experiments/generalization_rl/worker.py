"""One checkpoint per process. Only the CPU judge sees the test cases."""

import sys
from concurrent.futures import ThreadPoolExecutor

from design import OUT, STEPS, digest, save
from grade import start, grade
from protocol import JOBS, DRAWS, frozen, folder, tasks, part, check, checked


def run(key):
    import torch
    from rollout import write
    from sample import sample
    from slime_hidden import SlimePolicy
    from weights import restore

    seed, arm = JOBS[key]
    work = list(tasks(frozen()))
    root = OUT / key
    root.mkdir(exist_ok=True)
    torch.cuda.set_device(0)
    engine = SlimePolicy(0, 16, nccl_port=30180 + list(JOBS).index(key))
    try:
        engine.model.load_state_dict(restore(arm, STEPS, source=folder(seed)))
        engine.sync()
        judge = start("eval")

        def classify(path, rows, batch, first):
            grade(judge, rows)
            for r in rows:
                r["length"] = len(r.pop("tokens"))
            check(rows, batch, first)
            write(path, rows)
            print("GRADED", path.name, len(rows), flush=True)

        try:
            with ThreadPoolExecutor(1) as pool:
                pending = None
                for n, batch, first in work:
                    path = part(key, n)
                    if path.exists():
                        checked(path, batch, first)
                        continue
                    rows = sample(engine, batch, DRAWS, first)
                    check(rows, batch, first, False)
                    print("SAMPLED", n, len(rows), flush=True)
                    if pending:
                        pending.result()
                    pending = pool.submit(classify, path, rows, batch, first)
                if pending:
                    pending.result()
        finally:
            judge.stdin.close()
            assert judge.wait(timeout=60) == 0
    finally:
        engine.engine.shutdown()
    files = {part(key, n).name: digest(part(key, n)) for n, _, _ in work}
    save(root / "done.json", dict(plan=digest(OUT / "plan.json"), key=key, files=files))


if __name__ == "__main__":
    run(sys.argv[1])
