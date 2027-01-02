"""Run CPU-only checks without sampling any held-out problem."""

import tempfile
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from batch_judge import private_runner
import grade42
from grade42 import grade, per_question
from panel import RUN, DEST, ARMS, sha, read
from primary import DEST as PRIMARY
from census import BASE, history, norm, family


def panels():
    used, old, _ = history()
    seen = set()
    signatures = set()
    for root in (PRIMARY, DEST):
        plan = read(root / "plan.json")
        assert all(sha(root / name) == h for name, h in plan["data"].items())
        tests = read(root / "tests.json")
        meta = read(root / "provenance.json")
        prompts = read(root / "prompts.json")
        assert len(tests) == len(meta) == len(prompts) == plan["n"]
        assert all(
            sha(BASE / name) == expected
            for name, expected in read(root / "audit.json")["manifests"].items()
        )
        for q, r in zip(prompts, meta, strict=True):
            k = q["id"]
            assert (
                k == r["id"] and k not in used and k not in seen and not q["examples"]
            )
            assert r.get("cf_id") not in old
            assert family(q["prompt"]) not in signatures
            assert len(tests[k]) == len({norm(x) for x, y in tests[k]}) == 10
            seen.add(k)
            signatures.add(family(q["prompt"]))
        print(root.name, Counter(r["source"] for r in meta))
    print("fresh and disjoint", len(seen))


def reference():
    tests = read(RUN / "dev.json")
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(2) as pool:
        check = private_runner(tmp)
        for arm in ARMS:
            root = RUN / "42" / arm
            answers = read(root / "dev-0.json")
            masks = read(root / "strict-0.json")
            chosen = [
                next(i for i, m in enumerate(masks) if m.startswith(start))
                for start in ["1" * 10, "0", "I", "E"]
            ]
            actual = list(pool.map(lambda i: grade(check, tests, answers[i]), chosen))
            print(arm, [r["status"] for r in actual])
            assert [r["status"] == "pass" for r in actual] == [
                True,
                False,
                False,
                False,
            ]
    rows = [
        dict(
            id="demo",
            status="pass" if i == 0 else "wrong",
            checked=10,
            tokens=10,
            truncated=False,
        )
        for i in range(16)
    ]
    rates = per_question(rows)
    assert all(rates[f"pass@{k}"] == k / 16 for k in (1, 4, 8, 16))
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.object(grade42, "DEST", Path(tmp)),
        patch.object(grade42, "blocks", lambda: [0]),
    ):
        records = {(0, a): dict(device="cpu", scores=rows) for a in ARMS}
        grade42.report(records, [dict(id="demo", source="test")], True)
        assert read(Path(tmp) / "summary.json")["metrics"]["all"]["pass@1"]["ci"] == [
            0.0,
            0.0,
        ]
        print("paired report ok")


if __name__ == "__main__":
    panels()
    reference()
