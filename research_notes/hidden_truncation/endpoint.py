"""Read-only diagnostics for final training runs and paired independent samples."""

import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from analyze import MAIN, ROOT, base_difficulty, loads, features


def training(job):
    seed, arm = job
    base = base_difficulty(seed)
    path = MAIN / str(seed) / arm
    c = Counter()
    for step in range(1, 801):
        data = loads((path / f"batch-{step}.json").read_bytes())
        assert (data["seed"], data["arm"], data["step"]) == (seed, arm, step)
        passed = {i // 4 for i, _, ok in data["decision"]["trail"] if ok}
        active = {i // 4 for i, r in enumerate(data["rows"]) if r["adv"] > 0}
        for i, r in enumerate(data["rows"]):
            if r["stopped"]:
                continue
            assert len(r["tokens"]) == 2048 and r["adv"] <= 0
            c["cut"] += 1
            c["hard"] += base[r["id"]] == 0
            c["first_pass"] += i // 4 in passed
            c["paired"] += i // 4 in active
            c["negative"] += r["adv"] < 0
            c["quarter" + str((step - 1) // 200 + 1)] += 1
            tail = [s.strip() for s in r["response"].split("\n")[:-1] if s.strip()][
                -20:
            ]
            c["comments"] += (
                len(tail) == 20 and sum(s.startswith("#") for s in tail) >= 16
            )
    result = loads((path / "result.json").read_bytes())
    assert c["cut"] == result["train"]["truncated"]
    c["dev_cut"] = result["dev"]["truncated"]
    return seed, arm, dict(sorted(c.items()))


def paired(rows):
    c = Counter()
    for r in rows:
        a, b, x, y = [
            round(float(r[k]) * 16)
            for k in (
                "confirm4_truncated",
                "rotate_truncated",
                "confirm4_pass@1",
                "rotate_pass@1",
            )
        ]
        assert a + x <= 16 and b + y <= 16
        c["cuts"] += a
        c["delta"] += a - b
        c["wins"] += x - y
        c["both_zero"] += (a - b) * (x + y == 0)
        c["rotate_zero"] += (a - b) * (y == 0)
        c["extra"] += max(a - b, 0)
        c["all_cut"] += a == 16
        c["unobserved"] += (16 - b) * (a == 16)
        c["all_cut_other_wins"] += y * (a == 16)
        for name, rate in (
            ("self", x / max(1, 16 - a)),
            ("baseline", y / max(1, 16 - b)),
        ):
            c[name] += (a - b) * rate
            c[name + "_only_extra"] += max(0, a - b) * rate
    return {
        k: round(v * 100 / (16 * len(rows)), 3)
        if k in ("self", "baseline", "self_only_extra", "baseline_only_extra", "wins")
        else v
        for k, v in c.items()
    }


def inspect_generation(panel, n, arm):
    folder = ROOT / (
        "independent-cure-42-01" if panel == "primary" else "independent-42-01"
    )
    c = Counter()
    for i in range(0, n, 4):
        name = f"{i:04d}-{arm}.json"
        path = folder / "gpu-only" / name
        if not path.exists():
            path = folder / name
        batch = loads(path.read_bytes())
        assert batch["device"] != "cpu"
        for r in batch["rows"]:
            c["total"] += 1
            if not r["stopped"]:
                assert len(r["tokens"]) == 2048
                c["cut"] += 1
                c["comment_tail"] += features(r["response"])["comment_tail"]
                c["one_fence"] += r["response"].count("```") == 1
    assert c["total"] == n * 16
    print(panel, arm, dict(c))


def independent():
    with (ROOT / "seed42-independent-results/questions.csv").open() as f:
        rows = list(csv.DictReader(f))
    for stage in ("initial", "gpu_only"):
        for panel, n in (("primary", 639), ("extension", 238)):
            group = [r for r in rows if r["stage"] == stage and r["panel"] == panel]
            assert len(group) == len({r["id"] for r in group}) == n
            print(stage, panel, paired(group))


if __name__ == "__main__":
    independent()
    for panel, n in (("primary", 639), ("extension", 238)):
        for arm in ("confirm4", "rotate"):
            inspect_generation(panel, n, arm)
    with ThreadPoolExecutor(4) as pool:
        for row in pool.map(
            training,
            [
                (s, a)
                for s in (42, 137)
                for a in ("confirm4", "rotate", "matched", "sequential4")
            ],
        ):
            print(*row, flush=True)
