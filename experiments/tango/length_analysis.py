"""Audit 4096-token MATH-500 generations and reapply the shorter cap to the very same runs."""

import argparse
from pathlib import Path
from collections import Counter
import json
import numpy as np
from transformers import AutoTokenizer

from check import digest
from core import grade, last_box
from fixed_design import ARMS, MODEL, design, read, save, sampling_seed, inline_limit
from fixed_analysis import paired, table

ROOT = Path("runs/tango/fixed-judge-eurus-02/seed-42")
LONG = Path("runs/tango/eval-4096-step175")
SHORT_CAP, LONG_CAP = 1536, 4096
CASES = [f"{arm}-175" for arm in ARMS] + ["fn10-125"]


def same_run_short(record):
    """A greedy run can earn credit by the old limit only if it stopped in time."""
    return record["length"] <= SHORT_CAP and record["correct"]


def cap_sweep(case, rows):
    for cap in (SHORT_CAP, 2048, 3072, LONG_CAP):
        correct = sum(r["new_4096"] and r["new_length"] <= cap for r in rows)
        cut = sum(r["new_cut"] or r["new_length"] > cap for r in rows)
        if cap == SHORT_CAP:
            assert correct == sum(r["same_run_1536"] for r in rows)
            assert cut == sum(r["same_run_cut"] for r in rows)
        yield dict(
            case=case,
            limit=cap,
            n=len(rows),
            correct=correct,
            truncated=cut,
            finished_incorrect=len(rows) - correct - cut,
        )


def contrast(rows, a, b):
    left, right = rows[a], rows[b]
    result = []
    for name in ["archived_1536", "same_run_1536", "new_4096", "extra_correct"]:
        i, j = ([r[name] for r in arm] for arm in (left, right))
        result.append(
            dict(
                model=a,
                reference=b,
                metric=name,
                correct_or_gained=sum(i),
                reference_count=sum(j),
                **paired(i, j),
            )
        )
    return result


def transitions(rows, reference):
    # Track both sides of the original gap, including newly correct answers
    # on the reference side when the limit is raised.
    model = "fn10-175"
    counts = Counter()
    for current, ref in zip(rows[model], rows[reference], strict=True):
        assert current["id"] == ref["id"]

        def short(r):
            return (
                "correct"
                if r["archived_1536"]
                else ("cut" if r["archived_cut"] else "wrong")
            )

        def long(r):
            return "correct" if r["new_4096"] else ("cut" if r["new_cut"] else "wrong")

        counts[(short(current), short(ref), long(current), long(ref))] += 1
    return [
        dict(
            model=model,
            reference=reference,
            model_old=k[0],
            reference_old=k[1],
            model_long=k[2],
            reference_long=k[3],
            questions=n,
        )
        for k, n in sorted(counts.items())
    ]


def audit(case, tokenizer, test, cfg, *, directory=LONG):
    arm, t = case.split("-")
    t = int(t)
    path = directory / case
    ckpt = ROOT / arm / f"ckpt-{t}" if t else ROOT / cfg["adapter"]
    stamp = json.loads((path / "metadata.json").read_text())
    native = stamp.get("source") == "inline"
    assert inline_limit(ROOT, t, cfg) == (LONG_CAP if native else SHORT_CAP)
    update = (
        json.loads((ckpt / "update.json").read_text())
        if t
        else dict(digest=cfg["initial"], version=0)
    )
    assert t in cfg["eval_steps"] and (t or arm == "baseline")
    assert stamp["questions"] == len(test)
    assert stamp["adapter"] == update["digest"] == digest(ckpt)
    assert t == update["version"] == stamp["step"] and arm == stamp["arm"]
    assert stamp["max_tokens"] == LONG_CAP and stamp["temperature"] == 0
    assert stamp["max_input"] + LONG_CAP <= stamp["context"]
    original = read(ROOT / arm / f"eval-{t}.jsonl")
    outputs = read(path / "outputs.jsonl")
    results = read(path / "results.jsonl")
    assert len(original) == len(test) == len(outputs) == len(results) == 500
    pairs = []
    for j, (q, old, new, raw) in enumerate(
        zip(test, original, results, outputs, strict=True)
    ):
        assert (
            q["id"] == new["id"] == old["id"] and new["version"] == old["version"] == t
        )
        assert (
            old["seed"] == new["seed"] == sampling_seed(cfg, t) + j
            and old["slot"] == new["slot"] == j
        )
        tokens = raw.pop("tokens")
        assert raw == {k: v for k, v in new.items() if k != "correct"}
        assert len(tokens) == new["length"] and 0 < len(tokens) <= LONG_CAP
        assert tokenizer.decode(tokens, skip_special_tokens=True) == new["response"]
        assert (tokens[-1] in {tokenizer.eos_token_id, tokenizer.pad_token_id}) == (
            new["status"] == "stop"
        )
        if native:
            assert old == new and new["eval_limit"] == LONG_CAP
        grading = [(new, LONG_CAP)] if native else [(old, SHORT_CAP), (new, LONG_CAP)]
        for row, cap in grading:
            assert row["status"] in ("length", "stop")
            assert row["length"] <= cap and (
                row["status"] != "length" or row["length"] == cap
            )
            assert row["final"] == last_box(row["response"])
            assert row["correct"] == (
                row["status"] == "stop" and grade(q["label"], row["response"])
            )
        truncated = old["status"] == "length"
        matching = (
            tokenizer.decode(tokens[:SHORT_CAP], skip_special_tokens=True)
            == old["response"]
        )
        short = same_run_short(new)
        pairs.append(
            dict(
                case=case,
                id=q["id"],
                archived_1536=None if native else old["correct"],
                archived_cut=None if native else truncated,
                archived_length=None if native else old["length"],
                prefix_identical=None if native else matching,
                same_run_1536=short,
                same_run_cut=new["length"] > SHORT_CAP,
                new_4096=new["correct"],
                new_cut=new["status"] == "length",
                new_missing=new["status"] == "stop" and not new["final"],
                new_length=new["length"],
                extra_correct=new["correct"] and not short,
            )
        )
    return pairs


def totals(case, rows):
    def count(field):
        return sum(r[field] for r in rows)

    stats = {
        name: count(name) if rows[0][name] is not None else None
        for name in [
            "archived_1536",
            "archived_cut",
            "prefix_identical",
            "same_run_1536",
            "same_run_cut",
            "new_4096",
            "new_cut",
            "new_missing",
            "extra_correct",
        ]
    }
    assert count("new_4096") == count("same_run_1536") + count("extra_correct")
    assert count("extra_correct") <= count("same_run_cut") - count("new_cut")
    summary = dict(
        case=case,
        n=len(rows),
        **stats,
        accuracy_4096_pct=count("new_4096") / 5,
        mean_generated_tokens=np.mean([r["new_length"] for r in rows]),
        median_generated_tokens=np.median([r["new_length"] for r in rows]),
    )
    if stats["archived_1536"] is None:
        return summary
    return dict(
        **summary,
        net_vs_archived=count("new_4096") - count("archived_1536"),
        archived_cut_to_correct=sum(r["archived_cut"] and r["new_4096"] for r in rows),
        archived_cut_same_prefix_correct=sum(
            r["archived_cut"] and r["prefix_identical"] and r["new_4096"] for r in rows
        ),
        archived_correct_lost=sum(
            r["archived_1536"] and not r["new_4096"] for r in rows
        ),
        archived_wrong_finished_to_correct=sum(
            not r["archived_1536"] and not r["archived_cut"] and r["new_4096"]
            for r in rows
        ),
    )


def main(out, partial=False):
    cfg = design(ROOT)
    assert cfg["eval_limit"] == SHORT_CAP
    test = read(ROOT / "eval.jsonl")
    assert len({r["id"] for r in test}) == 500
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    out.mkdir(parents=True, exist_ok=True)
    data = {}
    totals_rows = []
    for case in CASES:
        if partial and not (LONG / case / "results.jsonl").exists():
            continue
        data[case] = audit(case, tokenizer, test, cfg)
        totals_rows.append(totals(case, data[case]))
        print(totals_rows[-1], flush=True)
    table(out / "totals.csv", totals_rows)
    table(out / "questions.csv", [r for rows in data.values() for r in rows])
    table(
        out / "limits.csv",
        [result for case, rows in data.items() for result in cap_sweep(case, rows)],
    )
    contrasts = []
    for a, b in [(case, "baseline-175") for case in CASES[1:5]] + [
        ("fn10-175", "fn10-125")
    ]:
        if a in data and b in data:
            contrasts.extend(contrast(data, a, b))
    table(out / "comparisons.csv", contrasts)
    if not partial:
        assert len(data) == 6 and len(contrasts) == 20
        table(
            out / "transitions.csv",
            transitions(data, "baseline-175") + transitions(data, "fn10-125"),
        )
        save(
            out / "verification.json",
            dict(
                checked_cases=list(data),
                questions_per_case=len(test),
                graded_outputs=2 * len(data) * len(test),
                original_eval_limit=cfg["eval_limit"],
                new_eval_limit=LONG_CAP,
                seed=cfg["seed"],
                checkpoint_digests_match=all(
                    json.loads((LONG / k / "metadata.json").read_text())["adapter"]
                    == digest(ROOT / k.split("-")[0] / ("ckpt-" + k.split("-")[1]))
                    for k in data
                ),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    main(args.out, args.partial)
