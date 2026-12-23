"""Estimate exposure to persistent reward errors without changing any model.

The archived pool contains extracted answers from voting, not solver training
rollouts. Grade in the solver direction against the vote winner. No gold labels.
"""

import json
import re
import sys
from math import comb
from pathlib import Path
from statistics import mean

from mathruler.grader import grade_answer


def selected(pool, name):
    rows = []
    for shard in range(8):
        path = pool / f"{name}_{shard}_results.json"
        for row in json.loads(path.read_text()):
            if (
                3 <= row["votes"] <= 7
                and row["answer"] not in ("", "None")
                and not row["upstream_excluded"]
            ):
                assert 1 <= len(row["results"]) <= 10
                rows.append(row)
    assert (
        len(rows) == json.loads((pool / f"{name}.selection.json").read_text())["kept"]
    )
    return rows


def replay(rows, matches):
    positives = negatives = fp = fn = missing = 0
    all_lost = 0
    group_sizes = []
    for row in rows:
        ref = row["answer"]
        pos = dropped = 0
        for answer in row["results"]:
            if matches[answer, ref]:
                pos += 1
                dropped += bool(re.fullmatch(r"\\frac\{[0-9]+\}\{[0-9]+\}", answer))
            else:
                negatives += 1
                fp += answer != "None" and ref in answer
        missing += 10 - len(row["results"])
        positives += pos
        fn += dropped
        if pos:
            group_sizes.append(pos)
            all_lost += dropped == pos
    assert positives + negatives + missing == 10 * len(rows)
    # With a uniform draw of exactly fn positive answers, all k matches of
    # one question are dropped with probability C(fn, k) / C(positives, k).
    equal_count = sum(comb(fn, k) / comb(positives, k) for k in group_sizes)
    iid_loss = sum(0.1**k for k in group_sizes)
    return dict(
        pool_entries=len(rows),
        missing_excluded=missing,
        reference_matches=positives,
        reference_nonmatches=negatives,
        fp_substring=fp,
        fp_rate=round(fp / negatives, 6),
        fn_fraction=fn,
        fn_rate=round(fn / positives, 6),
        entries_with_matches=len(group_sizes),
        entries_losing_all_matches_fn_fraction=all_lost,
        expected_entries_losing_all_matches_fn_uniform_same_count=round(equal_count, 4),
        expected_entries_losing_all_matches_fn_independent_10pct=round(iid_loss, 4),
    )


def main(root):
    assert json.loads((root / "status.json").read_text())["stage"] == "complete"
    audit = json.loads((root / "audit.json").read_text())["training"]
    rounds = [selected(root / "generated_question", f"pool{i}") for i in (1, 2, 3)]
    pairs = sorted(
        {(a, r["answer"]) for rows in rounds for r in rows for a in r["results"]}
    )
    matches = {pair: bool(grade_answer(*pair)) for pair in pairs}
    output = {"vote_replay": [], "solver_fixed_trajectory_expectations": []}
    for i, rows in enumerate(rounds, 1):
        output["vote_replay"].append(dict(round=i, **replay(rows, matches)))
        data = audit[f"s{i}"]
        steps = data["steps"]
        assert len(steps) == 15 and data["sampled_outputs"] == 38400
        p = mean(s["accuracy"] for s in steps)
        n = data["sampled_outputs"]
        output["solver_fixed_trajectory_expectations"].append(
            dict(
                round=i,
                responses=n,
                original_pass_rate=round(p, 6),
                expected_fp_10pct=round(n * (1 - p) * 0.1),
                expected_fn_10pct=round(n * p * 0.1),
                share_added_among_passes_fp_10pct=round(
                    (1 - p) * 0.1 / (p + (1 - p) * 0.1), 6
                ),
            )
        )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
