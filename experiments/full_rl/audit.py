"""Read committed steps only. Recompute the two scoring rules on each actual batch."""

import argparse
import json
from collections import Counter

from plan import BATCH, OUT, assign, groups, training_order


def audit(folder):
    plan = json.loads((folder / "run.json").read_text())
    k = plan["k"]
    stats = Counter()
    stage = "formation" if plan["first"] == 1 else "repair"
    pool = list(
        map(
            json.loads, (OUT / f"{plan['task']}_{stage}.jsonl").read_text().splitlines()
        )
    )
    order = training_order(
        pool, plan["seed"], plan["first"], plan["last"] - plan["first"] + 1
    )
    for step in range(plan["first"], plan["last"] + 1):
        path = folder / f"step-{step}.json"
        if not path.exists():
            break
        s = json.loads(path.read_text())
        rows = []
        for rank in range(4):
            part = [
                json.loads(x)
                for x in (folder / f"paid-{step}-{rank}.jsonl").read_text().splitlines()
            ]
            assert len(groups(part)) == 8
            rows.extend(part)
        offset = (step - plan["first"]) * BATCH
        assert [g[0]["id"] for g in groups(rows)] == [
            q["id"] for q in order[offset : offset + BATCH]
        ]
        assert len(groups(rows)) == BATCH and len(rows) == s["answers"]
        assert s["parameters"] == 1720574976 and (
            not s["updated"] or s["replicas_match"]
        )
        if step == 1 and folder.name != "W":
            shared = [
                json.loads(x)
                for rank in range(4)
                for x in (folder.parent / "W" / f"sample-1-{rank}.jsonl")
                .read_text()
                .splitlines()
            ]
            assert all(
                r["id"] == u["id"] and r["tokens"] == u["tokens"]
                for r, u in zip(rows, shared, strict=True)
            )
        expected = [r.copy() for r in rows]
        assign(expected, plan["arm"], plan["seed"], step, s.get("quota"))
        assert all(
            r["reward"] == e["reward"] and r["adv"] == e["adv"]
            for r, e in zip(rows, expected)
        )
        assert s["correct"] == sum(r["T"] for r in rows)
        assert s["paid_wrong"] == sum(r["reward"] and not r["T"] for r in rows)
        assert s["extra"] == sum(r["W"] and not r["T"] for r in rows)
        stats.update(
            steps=1,
            updates=int(s["updated"]),
            correct=s["correct"],
            paid_wrong=s["paid_wrong"],
            invalid=s["invalid"],
            answers=len(rows),
            unjudged=s["unjudged"],
            extra=s["extra"],
        )
        for g in groups(rows):
            assert len(g) == k or (plan["arm"] in "EF" and len(g) == 2 * k)
            assert abs(sum(r["adv"] for r in g)) < 1e-5
            t = sum(r["T"] for r in g)
            m = sum(r["W"] and not r["T"] for r in g)
            w = sum(r["valid"] and not r["T"] for r in g)
            if w:
                stats["switchable"] += int(0 < m < w)
                stats["expected_moved"] += m * (w - m) / w
            if not m:
                continue
            if t + m < len(g):
                if t:
                    stats["positive_to_negative"] += m
                else:
                    stats["positive_to_zero"] += m
                    if all(r["valid"] for r in g):
                        stats["positive_to_zero_all_valid"] += m
            elif t:
                stats["zero_to_negative"] += m
            else:
                stats["zero_to_zero"] += m
    assert (
        sum(
            stats[key]
            for key in [
                "positive_to_zero",
                "positive_to_negative",
                "zero_to_negative",
                "zero_to_zero",
            ]
        )
        == stats["extra"]
    )
    return dict(arm=folder.name, **stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["math", "code"])
    parser.add_argument("seed")
    a = parser.parse_args()
    for d in sorted((OUT / a.task / f"seed-{a.seed}").iterdir()):
        if (d / "run.json").exists():
            print(json.dumps(audit(d), indent=2))
