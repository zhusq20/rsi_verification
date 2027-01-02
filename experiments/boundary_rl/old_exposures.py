"""Recount mixed-reward groups in the earlier 512-problem experiment."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[2] / "runs/full_rl/feedback-01"


def load_count(f):
    s = json.loads(f.read_text())
    assert s["answers"] == 128 and s["active"] % 4 == 0
    return s["active"] // 4


def main():
    with ThreadPoolExecutor(6) as pool:
        for seed in (42, 137):
            batches = {}
            for arm in ("trunk", "stay", "switch"):
                offset = 0 if arm == "trunk" else 400
                d = ROOT / str(seed) / "p2" / arm
                batches[arm] = list(
                    pool.map(
                        load_count,
                        [d / f"step-{i}.json" for i in range(offset + 1, offset + 401)],
                    )
                )
            for arm in ("stay", "switch"):
                data = batches["trunk"] + batches[arm]
                print(
                    seed,
                    arm,
                    "mixed groups",
                    sum(data),
                    "per problem",
                    sum(data) / 512,
                    "first and last 80 fraction",
                    sum(data[:80]) / 2560,
                    sum(data[-80:]) / 2560,
                )


if __name__ == "__main__":
    main()
