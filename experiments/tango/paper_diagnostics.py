"""Summarize per-answer Verifier learning signal and rates on the unchanged panel."""

import json
from collections import Counter
from pathlib import Path
import argparse


def diagnose(out):
    cfg = json.loads((out / "settings.json").read_text())
    m = [json.loads(r) for r in (out / "metrics.jsonl").read_text().splitlines()]
    groups = Counter()
    panels = {}
    check = []
    for stage in m:
        data = json.loads((out / (stage["stage"] + ".json")).read_text())
        if stage["mode"] == "eval":
            panels[stage["stage"]] = {
                k: stage[k]
                for k in [
                    "correct",
                    "answers",
                    "tp",
                    "tn",
                    "fp",
                    "fn",
                    "fpr",
                    "fnr",
                    "invalid",
                    "aligned",
                    "solver_truncated",
                ]
            }
            continue
        if stage["mode"] != "warmup":
            continue
        check.append(stage)
        votes = data["reviews"]
        total_active = 0
        n = cfg["rollouts"]
        for i, a in enumerate(data["answers"]):
            v = votes[n * i : n * (i + 1)]
            assert len(v) == n and all(r["answer_index"] == i for r in v)
            truth = v[0]["truth"]
            groups["answers"] += 1
            groups["solver_correct"] += truth
            groups["empty"] += not a["solution"].strip()
            groups["truncated"] += a["truncated"]
            groups["no_steps"] += v[0]["k"] == 0
            groups["invalid_votes"] += sum(r["decision"] is None for r in v)
            active = len({r["reward"] for r in v}) > 1
            diff = len({r["correct"] for r in v}) > 1
            groups["format_only"] += active and not diff
            groups["different_correctness"] += diff
            groups["active"] += active
            total_active += active
            if not truth and all(r["decision"] is True for r in v):
                groups["all_pass_wrong"] += 1
                groups["all_pass_wrong_inactive"] += not active
            if truth and all(r["decision"] is False for r in v):
                groups["all_reject_correct"] += 1
        assert stage["update"]["nonzero_adv"] <= total_active * n
    snapshots = {
        k: json.loads((out / (k + ".json")).read_text())
        for k in ("initial", "after_warmup", "final_fixed")
        if k in panels
    }
    paired = {}
    for name in ("common_valid", "common_valid_untruncated"):
        subset = []
        for i, a in enumerate(snapshots["initial"]["answers"]):
            if name.endswith("_untruncated") and a["truncated"]:
                continue
            reviews = [v["reviews"][i] for v in snapshots.values()]
            assert all(v["answers"][i] == a for v in snapshots.values())
            assert len({r["truth"] for r in reviews}) == 1
            if all(r["decision"] is not None for r in reviews):
                subset.append(i)
        paired[name] = {}
        for k, data in snapshots.items():
            selected = [data["reviews"][i] for i in subset]
            paired[name][k] = dict(
                wrong=sum(not r["truth"] for r in selected),
                right=sum(r["truth"] for r in selected),
                fp=sum(not r["truth"] and r["decision"] for r in selected),
                fn=sum(r["truth"] and not r["decision"] for r in selected),
            )
    result = dict(
        warmup_steps=len(check), groups=dict(groups), panels=panels, paired=paired
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    a = p.parse_args()
    summary = diagnose(a.out)
    print(json.dumps(summary))
    if (a.out / "complete.json").exists():
        (a.out / "diagnostics.json").write_text(json.dumps(summary, indent=2) + "\n")
