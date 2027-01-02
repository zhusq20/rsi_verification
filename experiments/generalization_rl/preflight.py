"""Exercise the isolated judge and check all packed endpoints before scheduling."""

from data import sha
from design import OUT, read, save, digest, STEPS
from grade import start, grade
from protocol import frozen, JOBS, folder, tasks, DRAWS, check


def main():
    qs = frozen()
    judge = start("eval")
    for q in (qs[0], qs[-1]):
        y = q["tests"][0][1]
        rows = [
            dict(id=q["id"], stopped=stop, response=code)
            for stop, code in [
                (True, f"print({y!r})"),
                (True, "raise RuntimeError"),
                (False, "print(0)"),
                (True, "if"),
            ]
        ]
        grade(judge, rows)
        assert [r["scores"] for r in rows] == [
            "".join("P" if v == y else "W" for _, v in q["tests"]),
            "R" * 8,
            "I" * 8,
            "I" * 8,
        ]
    judge.stdin.close()
    assert judge.wait(timeout=60) == 0
    print("judge OK", flush=True)
    ids = set()
    for _, batch, first in tasks(qs):
        rows = [
            dict(
                id=q["id"],
                slot=i,
                seed=first + j * DRAWS + i,
                stopped=True,
                length=1,
                scores="P" * 8,
            )
            for j, q in enumerate(batch)
            for i in range(DRAWS)
        ]
        check(rows, batch, first)
        ids.update(r["seed"] for r in rows)
    assert len(ids) == len(qs) * DRAWS
    hashes = {}
    for key, (s, a) in JOBS.items():
        path = folder(s) / a / f"model-{STEPS}.zst"
        hashes[key] = sha(path)
        assert hashes[key] == read(path.with_suffix(".json"))["packed"]
        print(key, "OK", flush=True)
    assert len(set(hashes.values())) == len(JOBS)
    save(
        OUT / "preflight.json",
        dict(plan=digest(OUT / "plan.json"), hashes=hashes, judge=True),
    )


if __name__ == "__main__":
    main()
