"""Monitor whole visits. Fail on an incomplete dead run, report the last complete step."""

import json
import sys
import time
from pathlib import Path

from pairs import ROOT, SEEDS, ARMS
from speed_audit import DEST


def alive(path):
    f = Path("/proc") / path.read_text().strip() / "stat"
    return f.exists() and f.read_text().split()[2] != "Z"


def last_step(folder, prefix):
    low, high = 0, 401
    while high - low > 1:
        m = (low + high) // 2
        if (folder / f"{prefix}-{m}.json").is_file():
            low = m
        else:
            high = m
    return low


def run(target):
    prev = None
    since = time.monotonic()
    while True:
        steps = []
        for seed in SEEDS:
            for arm in ARMS:
                src = ROOT / str(seed) / arm
                n = last_step(src, "step")
                v = sum(
                    f.stat().st_size > 0 for f in (src / "evaluation").glob("*.jsonl")
                )
                ok = all(
                    (src / f"evaluation/complete-{i}.json").exists() for i in (0, 1)
                )
                if not ok and not alive(ROOT / f"{seed}-{arm}.log.pid"):
                    raise RuntimeError(f"{seed}-{arm} stopped near {n}")
                steps.append((n, v))
        audited = sum(
            1
            for l in (ROOT / "rejudge.log").read_text().splitlines()
            if l.startswith("checked ")
        )
        if not (DEST / "complete.json").exists() and not alive(ROOT / "rejudge.pid"):
            raise RuntimeError("Audit stopped")
        state = (steps, audited)
        if prev != state:
            since = time.monotonic()
        elif time.monotonic() - since > 900:
            raise TimeoutError(state)
        prev = state
        if target == 0 or (
            target == 13
            and (DEST / "complete.json").exists()
            and all(
                (ROOT / str(s) / a / f"evaluation/complete-{rank}.json").exists()
                for s in SEEDS
                for a in ARMS
                for rank in (0, 1)
            )
        ):
            break
        if 1 <= target <= 12:
            needed = (400 * target + 11) // 12
            if all(n >= needed for n, _ in steps) and all(
                (DEST / str(s) / a / f"audit-{i}.json").exists()
                for s in SEEDS
                for a in ARMS
                for i in range(1, needed + 1)
            ):
                break
        time.sleep(10)
    print(
        time.strftime("%F %T"),
        "training steps and eval files (42 R,B,137 R,B)",
        steps,
        "audit files",
        audited,
    )


if __name__ == "__main__":
    run(int(sys.argv[1]))
