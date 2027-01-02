"""Audit answer-level randomization support in old MATH groups. No training."""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / "runs/tango/fixed-judge-01"


def lines(file):
    with file.open() as f:
        yield from map(json.loads, f)


def archive():
    import pyarrow.parquet as pq

    sys.path.insert(0, str(ROOT / "research_notes/repair_study"))
    from pools import NUMBER

    questions = list(lines(RUN / "train.jsonl"))
    assert len({q["id"] for q in questions}) == len(questions) == 256
    source = {
        str(r["id"]): r["extra_info"]
        for r in pq.read_table(
            ROOT / "runs/tango/datasets/math7500_train.parquet"
        ).to_pylist()
    }
    table, requests = [], {}
    for step in range(1, 9):
        prompts = {
            r["key"]: r["messages"] for r in lines(RUN / f"monitor/{step}/blind.jsonl")
        }
        rows = list(lines(RUN / f"baseline/rewards-{step}.jsonl"))
        assert len(rows) == 128
        for j, row in enumerate(rows):
            q = questions[(step - 1) * 32 + j // 4]
            assert q["id"] == row["id"] and row["slot"] == j
            item = source[q["id"]]
            assert q["prompt"].strip() == item["question"].strip()
            a = item["answer"]
            m = NUMBER.search(a)
            if not (
                m
                and m[1] == q["label"]
                and "[asy]" not in q["prompt"]
                and a.count(r"\boxed{") == 1
            ):
                continue
            truth = row["truth"]
            key = row["key"]
            if truth is False:
                payload = json.loads(prompts[key][1]["content"])
                assert set(payload) == {"problem", "proposed_answer"}
                assert payload["problem"] == q["prompt"]
                assert (
                    hashlib.sha256(
                        json.dumps([q["id"], payload["proposed_answer"]]).encode()
                    ).hexdigest()
                    == key
                )
                requests[key] = dict(id=key, messages=prompts[key])
            table.append(
                dict(
                    id=q["id"],
                    step=step,
                    slot=j % 4,
                    old_grade={True: "pass", False: "fail", None: "invalid"}[truth],
                    wrong_key=key if truth is False else "",
                )
            )
    return table, requests


def collect(run, out):
    table, req = archive()
    settings = json.loads((run / "settings.json").read_text())
    assert settings["model"] == "4b" and settings["mode"] == "brief"
    assert (
        settings["trials"] == 1
        and settings["temperature"] == 0
        and settings["max_tokens"] == 1280
    )
    log = list(lines(run / "calls.jsonl"))
    verdicts = {r["id"]: r["verdict"] or "NA" for r in log}
    assert len(log) == len(req) and verdicts.keys() == req.keys()
    for r in table:
        r["brief"] = verdicts.get(r["wrong_key"], "")
    with out.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


def summary(path):
    groups = defaultdict(list)
    with path.open() as f:
        for r in csv.DictReader(f):
            assert (r["old_grade"] == "fail") == bool(r["wrong_key"])
            assert r["brief"] in (("YES", "NO", "NA") if r["wrong_key"] else ("",))
            groups[r["id"]].append(r)
    n = Counter()
    for rows in groups.values():
        assert len(rows) == 4 and {r["slot"] for r in rows} == set("0123")
        n["groups"] += 1
        n["answers"] += 4
        wrong = [r for r in rows if r["old_grade"] == "fail"]
        w = len(wrong)
        m = sum(r["brief"] == "YES" for r in wrong)
        z = sum(r["brief"] == "NA" for r in wrong)
        t = sum(r["old_grade"] == "pass" for r in rows)
        distinct = len({r["wrong_key"] for r in wrong})
        n["old_pass"] += t
        n["invalid"] += 4 - t - w
        n["wrong"] += w
        n["unique_wrong_requests"] += distinct
        n["no_verdict"] += z
        n["different_wrong_strings"] += distinct >= 2
        n["extra_rewards"] += m
        n["groups_with_extra"] += m > 0
        n["extra_above_mean"] += m if m + t < 4 else 0
        n["shufflable_groups"] += 0 < m < w
        n["shufflable_groups_yes_and_no"] += 0 < m < w - z
        n["extra_in_shufflable_groups"] += m if m < w else 0
        n["expected_extra_moved"] += m * (w - m) / w if w else 0
    print(json.dumps(n, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--inputs", type=Path)
    actions.add_argument("--collect", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if bool(args.out) != bool(args.collect):
        parser.error("--out and --collect must be used together")
    if args.inputs:
        _, req = archive()
        with args.inputs.open("x") as f:
            for r in req.values():
                print(json.dumps(r), file=f)
    else:
        if args.collect:
            collect(args.collect, args.out)
        summary(args.out or HERE / "groups.csv")
