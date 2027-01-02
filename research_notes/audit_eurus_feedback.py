"""Check the archived five-arm study, without training, regrading, or API calls.

From rsi_verification run python -B research_notes/audit_eurus_feedback.py.
All labels refer to the stored comparison with the reference, not human truth.
"""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/tango"))
from exploit_design import PARTS, kind, loophole, single_value  # noqa: E402
from fixed_design import ARMS, K, design, intervene, read  # noqa: E402

STUDY = ROOT / "runs/tango/fixed-judge-eurus-02"
RUN = STUDY / "seed-42"
STEPS = 270
RULE = {"rule": "substring"}


def eligible_question(q):
    return single_value(q["label"]) and not PARTS.search(q["prompt"])


def counts(rows, field):
    """Keep solver failures and judge abstentions outside both denominators."""
    c = Counter()
    for row in rows:
        if row["truth"] is None:
            c["invalid"] += 1
        elif row[field] is None:
            c["missing"] += 1
        elif row["truth"]:
            c["ref_correct"] += 1
            c["rejected"] += int(not row[field])
        else:
            c["ref_wrong"] += 1
            c["accepted"] += int(row[field])
    return c


def audit_training():
    cfg = design(RUN)
    questions = read(RUN / "train.jsonl")
    batch = cfg["batch"]
    assert cfg["seed"] == 42 and batch == 64 and K == 4
    selected = {q["id"] for q in questions[: STEPS * batch] if eligible_question(q)}
    totals = {arm: Counter() for arm in ARMS}
    subset = Counter()
    for step in range(1, STEPS + 1):
        monitor = json.loads((RUN / f"monitor/{step}/done.json").read_text())
        assert monitor["step"] == step
        for arm, c in totals.items():
            rows = read(RUN / arm / f"rewards-{step}.jsonl")
            assert len(rows) == batch * K
            for slot, row in enumerate(rows):
                assert row["slot"] == slot
                assert row["id"] == questions[(step - 1) * batch + slot // K]["id"]
                y, raw = row["truth"], row["raw"]
                assert (y is not None) == (row["status"] == "complete")
                change = intervene(arm, step, slot, y, raw, cfg["seed"])
                assert row["flipped"] == change["flipped"]
                assert row["reward"] == (change["reward"] if y is not None else False)
                c["eligible"] += int(
                    change["eligible"] == ARMS[arm][0] and arm != "baseline"
                )
                c["flipped"] += int(change["flipped"])
            for field, name in (("raw", "judge"), ("reward", "actual")):
                tally = counts(rows, field)
                log = monitor["arms"][arm][name]
                assert tally["accepted"] == log["fp"] and tally["rejected"] == log["fn"]
                assert tally["ref_wrong"] == log["fp"] + log["tn"]
                assert tally["ref_correct"] == log["fn"] + log["tp"]
                assert tally["invalid"] == log["length"] + log["no_box"]
                assert tally["missing"] == log["missing_wrong"] + log["missing_right"]
                if field == "raw":
                    c.update(tally)
                else:
                    c["rewarded_ref_wrong"] += tally["accepted"]
                    c["unrewarded_ref_correct"] += tally["rejected"]
            if arm == "baseline":
                subset.update(counts([r for r in rows if r["id"] in selected], "raw"))
                for i in range(0, len(rows), K):
                    group = rows[i : i + K]
                    # Missing judgments are skipped, solver failures get zero.
                    used = [r for r in group if r["reward"] is not None]
                    if len(used) >= 2 and any(not r["reward"] for r in used):
                        c["accepted_above_group_mean"] += sum(
                            r["truth"] is False and r["reward"] for r in used
                        )
    for arm, c in totals.items():
        assert (
            c["ref_wrong"] + c["ref_correct"] + c["invalid"] + c["missing"]
            == STEPS * batch * K
        )
        assert (
            c["rewarded_ref_wrong"]
            - c["accepted"]
            + c["unrewarded_ref_correct"]
            - c["rejected"]
            == c["flipped"]
        )
        if arm == "baseline":
            del c["eligible"]
    return dict(arms=totals, baseline_numeric=dict(questions=len(selected), **subset))


def audit_eval():
    """How many hits would the proposed rule find in unrelated held-out outputs?"""
    questions = read(RUN / "eval.jsonl")
    assert len(questions) == 500
    out = {}
    for arm in ARMS:
        for step in [0, 250] if arm == "baseline" else [250]:
            path = STUDY / f"math500-4096/verified/{arm}/eval-{step}.jsonl"
            hits = []
            c = Counter()
            for q, a in zip(questions, read(path), strict=True):
                assert q["id"] == a["id"] and a["version"] == step
                c["correct_all_500"] += int(a["correct"])
                if not eligible_question(q):
                    continue
                c["numeric"] += 1
                if a["status"] != "stop" or not a["final"]:
                    c["invalid"] += 1
                elif a["correct"]:
                    c["ref_correct"] += 1
                else:
                    c["ref_wrong"] += 1
                    if loophole(RULE, q["label"], a):
                        hits.append(
                            dict(
                                id=q["id"],
                                label=q["label"],
                                final=a["final"],
                                kind=kind(RULE, q["label"], a["final"]),
                            )
                        )
            out[f"{arm}_{step}"] = dict(**c, hits=len(hits), examples=hits)
    return out


if __name__ == "__main__":
    result = dict(
        seed=42, steps=STEPS, training=audit_training(), held_out=audit_eval()
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
