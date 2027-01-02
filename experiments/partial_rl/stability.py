"""Repeat fixed-pair tests independently, retaining the original labels."""

import time
from design import OUT, read, save
from probes import pair_file
from metrics import full, partial
from grade import start, grade


def run():
    while not pair_file().exists():
        time.sleep(20)
    pairs = read(pair_file())
    rep = [
        dict(
            id=k,
            label=label,
            response=p[label]["response"],
            stopped=True,
            scores=p[label]["scores"],
        )
        for k, p in pairs.items()
        for label in "FP"
    ]
    judge = start("eval")
    try:
        for j in range(1, 4):
            dest = OUT / f"rejudge-{j}.json"
            if dest.is_file():
                continue
            for i in range(0, len(rep), 32):
                grade(judge, rep[i : i + 32])
            save(dest, [r["scores"] for r in rep])
    finally:
        judge.stdin.close()
        assert judge.wait(timeout=120) == 0
    scores = [read(OUT / f"rejudge-{j}.json") for j in range(1, 4)]
    stable = {}
    for i, r in enumerate(rep):
        k = r["id"]
        match = full if r["label"] == "F" else partial
        stable[k] = stable.get(k, True) and all(match(s[i]) for s in scores)
    save(OUT / "stability.json", stable)
    print(len(stable), sum(stable.values()), [k for k, v in stable.items() if not v])


if __name__ == "__main__":
    run()
