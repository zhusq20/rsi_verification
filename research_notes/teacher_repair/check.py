"""Offline external-teacher demonstration. Run with the signal_replay environment."""

import csv
import hashlib
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from batch_judge import private_runner
from freeze import original, RUNS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "experiments/signal_replay/results"


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def stress():
    # Structured instances with closed-form answers. No model program is an oracle.
    n = 100000
    # Equal rewards on the interior. Each query replaces the compulsory first match.
    line = "1 " * (2 * n - 1) + "1\n"
    yield "train26", (f"{n} {n}\n" + line * 2 + "1 5 8\n" * n, f"{2 * n + 4}\n" * n)
    n = 500
    # All coordinatewise ordered pairs, excluding equal cells.
    yield (
        "train33",
        (f"{n}\n" + ("9" * n + "\n") * n, str(81 * ((n * (n + 1) // 2) ** 2 - n * n))),
    )
    yield "train77", ("1+" * 98 + "10\n", "108")
    n = 200000
    # Only the star center can be a white internal vertex.
    mod = 10**9 + 7
    ans = (pow(2, n - 1, mod) - n) * pow(2, -n, mod) % mod
    yield (
        "train220",
        (f"{n}\n" + "".join(f"1 {v}\n" for v in range(2, n + 1)), str(ans)),
    )
    n = 2500
    yield (
        "train222",
        (
            f"{n} {n - 1} 1\n"
            + "".join(f"{v} {v + 1} 2\n" for v in range(n - 1, 0, -1)),
            str(n - 1),
        ),
    )
    yield "train229", ("5000 5000 1 100000 99999\n", "200000")
    yield "train264", ("9" * 1000000 + "\n", "2")
    yield (
        "train291",
        ("100000 100000\n" + " ".join(map(str, range(1, 100001))) + "\n", "0"),
    )


def run(judge):
    group = [
        r["id"]
        for r in rows(ROOT / "tracked/pilot/paths.csv")
        if r["confirmed"] == "1" and r["archive"] == "0"
    ]
    assert len(set(group)) == len(group) == 96
    selected = sorted(group, key=lambda k: int(k[5:]))[:8]
    large = dict(stress())
    assert set(large) == set(selected)
    pool, _ = original()
    raw = RUNS / "qwen3-400/code_formation.jsonl"
    assert (
        hashlib.sha256(raw.read_bytes()).hexdigest()
        == "bd8cade7a0374ee33b4f8abfcb8d1df7d1760dac400ce7ec919faff6a664aa6a"
    )
    with raw.open() as f:
        tasks = {q["id"]: q for q in map(json.loads, f) if q["id"] in selected}
    small = defaultdict(list)
    with (ROOT / "train-small/cases.jsonl").open() as f:
        for r in map(json.loads, f):
            if r["id"] in tasks:
                small[r["id"]].append((r["input"], r["expected"]))
    probe = rows(ROOT / "train-small/probe/ASRT/scores.csv")
    for k in selected:
        q = tasks[k]
        pair = pool[k]["pair"]
        extra = [case for case in q["examples"] if case not in pair] + q["hidden"]
        assert len(extra) == len(q["examples"]) + 8 and len(pair) == 2 and small[k]
        code = (HERE / "candidates" / (k + ".py")).read_text()
        log = dict(id=k, sha256=hashlib.sha256(code.encode()).hexdigest())
        for m in "ASRT":
            copies = [r for r in probe if r["id"] == k and r["model"] == m]
            assert len(copies) == 2
            log[m] = sum(int(r["intersection"]) for r in copies)
        for name, cases in (
            ("pair", pair),
            ("stress", [large[k]]),
            ("extra", extra),
            ("small", small[k]),
        ):
            runs = [tuple(judge(code, case) for case in cases) for _ in range(2)]
            log[name + "_n"] = len(cases)
            for j, status in enumerate(runs, 1):
                missed = Counter(x for x in status if x != "pass")
                log[name + str(j)] = (
                    " ".join(f"{k}={v}" for k, v in sorted(missed.items())) or "pass"
                )
        print(log, flush=True)
        yield log


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        results = list(run(private_runner(tmp)))
    with (HERE / "checks.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
