"""Recompute and check paired endpoints from the frozen files and raw score records."""

from collections import Counter
from pathlib import Path
import math
import sys
import numpy as np
from panel import read, sha, ARMS, SEED


def verify(root):
    plan = read(root / "plan.json")
    qs = read(root / "questions.json")
    summary = read(root / "summary.json")
    assert summary["plan"] == sha(root / "plan.json")
    assert all(sha(root / f) == h for f, h in plan["data"].items())
    keys = [q["id"] for q in read(root / "prompts.json")]
    assert keys == [q["id"] for q in qs] and len(qs) == plan["n"]
    by_arm = []
    devices = []
    for arm in ARMS:
        rows = []
        via = []
        for f in sorted(root.glob(f"score-*-{arm}.json")):
            scores = read(f)
            p = f.with_name(f.name.removeprefix("score-"))
            assert scores["digest"] == sha(p)
            block = read(p)
            assert (
                block["arm"] == arm
                and block["plan"] == summary["plan"]
                and block["device"] == scores["device"]
            )
            for row, answer in zip(scores["scores"], block["rows"], strict=True):
                num = len(rows)
                assert all(row[k] == answer[k] for k in ("id", "seed", "slot"))
                assert (
                    row["id"] == keys[num // 16]
                    and row["slot"] == num % 16
                    and row["seed"] == plan["seed_offset"] + num
                )
                assert (
                    row["tokens"] == len(answer["tokens"]) and 0 < row["tokens"] <= 2048
                )
                assert (
                    row["truncated"]
                    == (answer["tokens"][-1] not in {151645, 151643})
                    == (not answer["stopped"])
                )
                if row["truncated"]:
                    assert row["tokens"] == 2048 and row["status"] == "invalid"
                if row["status"] == "pass":
                    assert row["checked"] == 10 and answer["stopped"]
                rows.append(row)
                via.append(scores["device"])
        assert len(rows) == 16 * len(qs)
        devices.append(via)
        successes = (
            np.array([r["status"] == "pass" for r in rows]).reshape(-1, 16).sum(1)
        )
        by_arm.append(successes)
        for k in [1, 4, 8, 16]:
            calc = [1 - math.comb(16 - int(v), k) / math.comb(16, k) for v in successes]
            assert np.allclose(calc, [q[arm][f"pass@{k}"] for q in qs])
            assert np.isclose(
                np.mean(calc), summary["metrics"]["all"][f"pass@{k}"][arm]
            )
        print(
            root,
            arm,
            len(rows),
            "strict",
            sum(successes),
            "solved",
            sum(successes > 0),
            "trunc",
            sum(r["truncated"] for r in rows),
            "tokens",
            sum(r["tokens"] for r in rows),
        )
    assert devices[0] == devices[1]
    if root.name == "gpu-only":
        assert set(devices[0]) == {"gpu"}
    p, q = by_arm
    delta = (p - q) / 16
    idx = np.random.default_rng(SEED).integers(len(qs), size=(5000, len(qs)))
    ci = np.percentile(delta[idx].mean(axis=1), [2.5, 97.5])
    assert np.allclose(ci, summary["metrics"]["all"]["pass@1"]["ci"])
    print(
        "paired",
        len(qs),
        100 * delta.mean(),
        100 * ci,
        "coverage",
        Counter(zip((p > 0).tolist(), (q > 0).tolist())),
    )
    return keys


if __name__ == "__main__":
    data = []
    for p in sys.argv[1:]:
        data += verify(Path(p))
    assert len(set(data)) == len(data)
