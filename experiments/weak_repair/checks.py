"""Run from the project environment. No sampling or updates."""

from protocol import ARMS, requests, rewards, schedule
from pathlib import Path
import importlib.util
import random
from collections import Counter
from report import measure


def checks():
    source = (
        Path(__file__).resolve().parents[2] / "research_notes/weak_repair/replay.py"
    )
    spec = importlib.util.spec_from_file_location("offline_policy", source)
    offline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(offline)
    sched = schedule()
    assert len(sched) == 96
    assert Counter(Counter(q["id"] for batch in sched for q in batch).values()) == {
        3: 380,
        4: 3,
    }
    names = dict(R="half_recycle", P="half_active", T="half_ties", U="half_two")
    for step in range(1, 301):
        rng = random.Random(42038300 + step)
        order = [rng.sample(range(4), 4) for _ in range(12)]
        rank = rng.sample(range(12), 12)
        marks = [
            rng.choices("PWRTI", weights=[step % 100, 40, 5, 3, 3], k=4)
            for _ in range(48)
        ]
        if step in (1, 2):
            marks = [["PW"[step - 1]] * 4 for _ in range(48)]
        for arm in ARMS:
            seen = set()

            def query(jobs):
                for i, t in jobs:
                    assert (i, t) not in seen and 0 <= t < 4
                    seen.add((i, t))
                    yield marks[i][t]

            trace = requests(arm, step, query)
            paid, used = offline.choose(
                names[arm], order, rank, lambda g, j, t: marks[g * 4 + j][t] == "P"
            )
            assert len(seen) == used <= 72
            rows = [
                dict(id=str(i // 4), slot=i % 4, scores=s) for i, s in enumerate(trace)
            ]
            c = rewards(rows, arm, step)
            assert c["calls"] == used
            assert [r["reward"] for r in rows] == list(paid.flatten())
            assert all(
                abs(sum(r["adv"] for r in rows[i : i + 4])) < 1e-6
                for i in range(0, 48, 4)
            )
    rows = [
        dict(scores=s, stopped=True, length=100)
        for s in [
            "PPPPPPPP",
            "WPWWPWWP",
            "PPPPPPPR",
            "PPPPPPPT",
            "IIIIIIII",
            "PWWPPPPW",
            "PPPPPPPW",
            "WWWWWWWW",
        ]
    ]
    m = measure(rows)
    assert (
        m["partial"] == 2 / 8
        and m["full"] == 1 / 8
        and m["pass8"] == 1
        and m["all_weak_wrong"] == 1 / 8
    )
    print(
        "1200 policy checks matched offline replay; schedule, budgets, advantage and metric checks passed"
    )


if __name__ == "__main__":
    checks()
