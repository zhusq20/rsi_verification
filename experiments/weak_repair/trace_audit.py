"""After each committed update, independently audit its samples. No training feedback."""

import time
from collections import Counter
from protocol import OUT, ARMS, STEPS, save, read, rewards
from grade import grade, start
from report import lines, write


def main():
    p = start("eval")
    totals = {a: Counter() for a in ARMS}
    table = []
    try:
        for step in range(1, STEPS + 1):
            for arm in ARMS:
                folder = OUT / arm
                path = folder / f"audit-{step}.json"
                step_path = folder / f"step-{step}.json"
                while not step_path.exists():
                    time.sleep(5)
                rows = lines(folder / f"batch-{step}.jsonl")
                old = [(r["reward"], r["adv"]) for r in rows]
                assert rewards(rows, arm, step) == read(step_path)["groups"]
                assert old == [(r["reward"], r["adv"]) for r in rows]
                original = [r["scores"] for r in rows]
                if path.exists():
                    scores = read(path)
                else:
                    grade(p, rows)
                    scores = [r["scores"] for r in rows]
                    save(path, scores)
                c = Counter()
                for a, b, (paid, adv) in zip(original, scores, old, strict=True):
                    assert len(b) == 8
                    changed = any(
                        x != "-" and (x == "P") != (y == "P") for x, y in zip(a, b)
                    )
                    wrong = "W" in b[4:]
                    full = b == "PPPPPPPP"
                    c.update(
                        programs=1,
                        changed=int(changed),
                        positive=int(adv > 0),
                        wrong_paid=int(paid and wrong),
                        wrong_positive=int(adv > 0 and wrong),
                        full_positive=int(adv > 0 and full),
                        old_partial=int(b[1] == "P" and wrong),
                        full=int(full),
                        invalid=int("I" in b),
                        wrong_mass=max(adv, 0) * wrong,
                        full_mass=max(adv, 0) * full,
                    )
                totals[arm].update(c)
                table.append(dict(arm=arm, step=step, **c))
            if step % 8 == 0:
                print(time.ctime(), step, totals, flush=True)
                write("trace.csv", table)
                write(
                    "trace-total.csv",
                    [dict(arm=a, steps=step, **totals[a]) for a in ARMS],
                )
    finally:
        p.stdin.close()
        assert p.wait(timeout=60) == 0


if __name__ == "__main__":
    main()
