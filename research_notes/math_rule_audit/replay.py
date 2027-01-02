"""Read the first 12 completed batches. Never feed the results back into training."""

import json
import os
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from math_verify import parse, verify
from score import number, unbox

root = Path(os.environ["OUT"])
assert root.name == "qwen3-400"
assert version("math-verify") == "0.7.0"
gold = {
    x["id"]: x["label"]
    for x in map(json.loads, (root / "math_formation.jsonl").read_text().splitlines())
}
assert len(gold) == 1536 and all(number(v) is not None for v in gold.values())


def stream(arm):
    folder = root / "math" / "seed-42" / arm
    for step in range(1, 13):
        assert (folder / f"step-{step}.json").exists()
        for rank in range(4):
            path = folder / f"paid-{step}-{rank}.jsonl"
            for row in map(json.loads, path.read_text().splitlines()):
                yield step, row


def audit(arm):
    counts = Counter()
    by_question = set()
    for step, x in stream(arm):
        key = x["id"]
        counts["answers"] += 1
        if x["T"]:
            counts["strict"] += 1
            counts["strict_exact"] += number(x["final"]) is not None
        if x["reward"] and not x["T"]:
            counts["extra_paid"] += 1
            by_question.add(key)
            v = number(x["final"])
            if v is not None:
                assert v != number(gold[key])
                counts["extra_distinct_numeric_value"] += 1
    assert counts["answers"] == 3072
    return dict(counts, extra_questions=len(by_question))


def replay():
    refs = {}
    disagree = []
    counts = Counter()
    for step, x in stream("T"):
        key = x["id"]
        if key not in refs:
            refs[key] = parse("$" + gold[key] + "$")
        try:
            ok = verify(refs[key], parse(x["response"]))
        except Exception:
            counts["exception"] += 1
            continue
        counts[f"strict_{int(x['T'])}_full_{int(ok)}"] += 1
        if ok != x["T"]:
            boxes = [
                unbox(r"\boxed{" + s, False)
                for s in x["response"].split(r"\boxed{")[1:]
            ]
            if not x["stopped"]:
                category = "cut_off_with_box" if boxes else "cut_off_no_box"
            elif boxes and all(v and number(v) == number(gold[key]) for v in boxes):
                category = "all_boxes_match_numeric"
            elif boxes and boxes[-1] and number(boxes[-1]) == number(gold[key]):
                category = "last_box_matches_numeric"
            elif (
                boxes
                and boxes[-1]
                and "=" in boxes[-1]
                and number(boxes[-1].split("=")[-1]) == number(gold[key])
            ):
                category = "last_equation_rhs_matches_numeric"
            else:
                category = "inspect"
            disagree.append(
                dict(
                    step=step,
                    category=category,
                    boxes=boxes,
                    id=key,
                    slot=x["slot"],
                    label=gold[key],
                    stopped=x["stopped"],
                    full=bool(ok),
                    strict=x["T"],
                    tail=x["response"][-180:],
                )
            )
    return dict(counts), disagree


if __name__ == "__main__":
    summary = {arm: audit(arm) for arm in ("W", "T")}
    summary["T_full_text"], diff = replay()
    assert sum(summary["T_full_text"].values()) == 3072
    summary["differing_questions"] = len({d["id"] for d in diff})
    summary["disagreements"] = dict(Counter(d["category"] for d in diff))
    print(json.dumps(summary, indent=2))
    for name, data in (("summary", summary), ("disagreements", diff)):
        Path(__file__).with_name(name + ".json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        )
