"""Check initialization, saved reward provenance, training speed and ETA."""

import datetime
import json
import statistics
from design import ARMS, OUT, STEPS, SEED, readfile


def report():
    schedule = readfile(OUT / "schedule.jsonl")
    for arm in ARMS:
        root = OUT / arm
        if not (root / "start-1.json").exists():
            print(arm, "waiting for initialization")
            continue
        init = json.loads((root / "start-1.json").read_text())
        assert (
            init["initial_step"] == init["optimizer_states"] == 0
            and init["seed"] == SEED
        )
        assert init["arm"] == arm and init["source"].endswith("Qwen3-1.7B")
        if not (root / "progress.json").exists():
            print(arm, "initialized at step zero")
            continue
        n = json.loads((root / "progress.json").read_text())["step"]
        hist = [
            json.loads((root / f"step-{i}.json").read_text()) for i in range(1, n + 1)
        ]
        for step in {1, n}:
            rows = sum(
                [readfile(root / f"paid-{step}-{r}.jsonl") for r in range(4)], []
            )
            assert len(rows) == 128
            for i, x in enumerate(rows):
                v = schedule[(step - 1) * 32 + i // 4]
                assert (x["id"], x["show"], x["pay"]) == (v["id"], v["show"], v[arm])
                assert x["reward"] == int(x["valid"] and x["tests"] == ["pass"])
                assert x["judge"] is None
        print(
            arm,
            "last step",
            n,
            "updates",
            sum(x["updated"] for x in hist),
            "rewards",
            sum(x["rewarded"] for x in hist),
            "of",
            128 * n,
            "matched",
            sum(x["matched_answers"] for x in hist) // 4,
            "of",
            32 * n,
        )
        times = [x["compute_s"] for x in hist[1:] or hist]
        saves = [
            x["elapsed_s"] - x["compute_s"]
            for x in hist
            if x["step"] == 1 or x["step"] % 10 == 0
        ]
        remaining = statistics.mean(times) * (STEPS - n) + statistics.mean(saves) * (
            (STEPS // 10) - (n // 10)
        )
        print(
            "compute seconds",
            [round(t, 1) for t in times[-12:]],
            "avg",
            round(statistics.mean(times), 1),
            "mean save",
            round(statistics.mean(saves), 1),
            "end projection",
            datetime.datetime.fromtimestamp(hist[-1]["end"] + remaining).isoformat(
                timespec="minutes"
            ),
        )


if __name__ == "__main__":
    report()
