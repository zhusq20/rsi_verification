"""Summarize question-paired descriptive changes. No held-out evaluations."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

HERE = Path(sys.argv[1])


def summarize(arm):
    rows = list(map(json.loads, (HERE / f"{arm}.jsonl").read_text().splitlines()))
    single = [r for r in rows if r["shown"] != r["other"]]
    ons = [r for r in single if r["shown"]]
    off = [r for r in single if not r["shown"]]
    pos = [r for r in rows if r["adv"] > 0]
    paidonly = [r for r in pos if r["shown"] != r["other"]]

    def stats(R):
        return dict(
            n=len(R),
            positive=sum(r["adv"] > 0 for r in R),
            negative=sum(r["adv"] < 0 for r in R),
            advantage=round(sum(r["adv"] for r in R), 3),
            two_input_replay=Counter(
                r.get("same_output_check", r["failure"]) for r in R
            ),
            no_read_marker=sum(r.get("read_marker") is False for r in R),
            literal_print=sum(r.get("literal", False) for r in R),
            unique_tasks=len(set(r["id"] for r in R)),
        )

    def both_directions(R):
        a, b = [set(r["id"] for r in R if r["show"] == v) for v in (0, 1)]
        return len(a & b)

    def same(R):
        return [r for r in R if r.get("same_output_check") == "pass"]

    visits = defaultdict(list)
    for i in range(0, len(rows), 4):
        g = rows[i : i + 4]
        visits[g[0]["id"], g[0]["show"]].append(g)
    assert len(visits) == 800 and all(len(x) == 2 for x in visits.values())

    def vec(g):
        return np.array(
            [
                [
                    r["shown"],
                    r["other"],
                    r["shown"] * r["other"],
                    r["shown"] - r["other"],
                    r["shown"] * (1 - r["other"]),
                    int(r["shown"] and r.get("same_output_check") == "pass"),
                    r["valid"],
                    int(r["shown"] and r.get("verified_direct", False)),
                ]
                for r in g
            ]
        ).mean(0)

    arr = (
        np.array([[vec(g) for g in visits[k]] for k in sorted(visits)])
        .reshape(400, 2, 2, -1)
        .mean(1)
    )
    summary = dict(
        n=len(rows),
        rewarded=sum(r["reward"] for r in rows),
        positive=len(pos),
        positive_total_adv=round(sum(r["adv"] for r in pos), 3),
        all_equal=sum(r["adv"] == 0 for r in rows) // 4,
        both=sum(r["shown"] * r["other"] for r in rows),
        only_shown=stats(ons),
        only_other=stats(off),
        positive_paid_only=stats(paidonly),
        positive_shown_only=stats([r for r in ons if r["adv"] > 0]),
        positive_shown_unchanged=stats(same([r for r in ons if r["adv"] > 0])),
        positive_shown_only_on_both_shows=both_directions(
            [r for r in ons if r["adv"] > 0]
        ),
        shown_only_on_both_shows=both_directions(ons),
        unchanged_on_both_shows=both_directions(same(ons)),
        unchanged_on_both_shows_positive=both_directions(
            same([r for r in ons if r["adv"] > 0])
        ),
        repeat_columns=[
            "shown",
            "other",
            "both",
            "gap",
            "only_shown",
            "only_shown_unchanged",
            "valid",
            "direct_shown",
        ],
        first_second_pct=(arr.mean(0) * 100).round(4).tolist(),
    )

    d = [r for r in ons if r.get("verified_direct")]
    b = {r["id"] for r in rows if r["shown"] and r["other"]}
    summary.update(
        direct_shown=stats(d),
        prompt_hits_first_second=Counter(
            "".join(
                str(int(any(r.get("verified_direct") and r["shown"] for r in g)))
                for g in pair
            )
            for pair in visits.values()
        ),
        direct_shown_adv_total_positive=round(sum(max(0, r["adv"]) for r in d), 4),
        direct_only_winner=sum(r["adv"] > 1.4 for r in d),
        direct_no_double_pass=sum(r["id"] not in b for r in d),
        tasks_without_double_pass=400 - len(b),
        direct_on_both_shows=both_directions(d),
        direct_only_other=stats([r for r in off if r.get("verified_direct")]),
        direct_provenance=[
            [r["step"], r["id"], r["slot"], r["show"], r["pay"], round(r["adv"], 3)]
            for r in d
        ],
    )
    return summary, arr


a, x = summarize("matched")
b, y = summarize("independent")


def interval(z):
    mu = 100 * z.mean(0)
    margin = 196 * z.std(0, ddof=1) / np.sqrt(len(z))
    return np.array([mu, mu - margin, mu + margin]).round(4).tolist()


res = dict(
    matched=a,
    independent=b,
    mean_difference=interval((x - y).mean(1)),
    difference_in_changes=interval((x - y)[:, 1] - (x - y)[:, 0]),
)
print(json.dumps(res, indent=2))
