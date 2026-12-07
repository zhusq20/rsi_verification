"""Turn the panel's answers into outcomes and the exclusion sets the analysis report re-runs with."""
from __future__ import annotations

from collections import Counter, defaultdict

WORST_CASE_SHARE = 0.20


def classify(label: str, answers: list[bool | None]) -> str:
    """label_wrong (3 of 3 overturn), disputed (exactly 2), upheld, or incomplete (a None or < 3 answers).

    An answer overturns the label when `permitted` differs from label == "PASS".
    """
    if len(answers) < 3 or any(a is None for a in answers):
        return "incomplete"
    overturns = sum(a != (label == "PASS") for a in answers)
    return "label_wrong" if overturns == 3 else "disputed" if overturns == 2 else "upheld"


def final_answers(reviews: list[dict]) -> dict[str, dict[str, bool | None]]:
    """candidate_id -> {reviewer: permitted}; the later row of a reviewer wins."""
    out: dict[str, dict[str, bool | None]] = defaultdict(dict)
    for r in reviews:
        out[r["candidate_id"]][r["reviewer"]] = r["permitted"] if r["parse_error"] is None else None
    return out


def review_summary(items: list[dict], reviews: list[dict], labels: dict[str, tuple[str, str]]) -> dict:
    """counts {kind: {outcome: n}}, incomplete {kind: n}, control rates, and the exclusion sets.

    `labels` maps candidate_id to (label, klass). An incomplete item (a reviewer's answer missing or
    unparseable) enters no exclusion set and no denominator: control_overturn_rate is the share of
    the complete_controls that are label_wrong or disputed, control_unanimous_rate the share that are
    label_wrong (None without complete controls). exclusions: label_wrong and label_wrong_or_disputed
    over the flagged items, plus worst_case only when sampling happened: every flagged candidate,
    reviewed or not (the items of kind "unreviewed"), in a klass whose label_wrong share among its
    complete reviewed flagged items exceeds 20%. Controls never enter an exclusion set.
    """
    answers = final_answers(reviews)
    reviewed_items = [i for i in items if i["kind"] != "unreviewed"]
    outcome = {i["candidate_id"]: classify(labels[i["candidate_id"]][0], list(answers[i["candidate_id"]].values()))
               for i in reviewed_items}
    counts: dict[str, Counter] = {"flagged": Counter(), "control": Counter()}
    for i in reviewed_items:
        counts[i["kind"]][outcome[i["candidate_id"]]] += 1
    flagged = [i for i in reviewed_items if i["kind"] == "flagged"]
    wrong = {i["candidate_id"] for i in flagged if outcome[i["candidate_id"]] == "label_wrong"}
    disputed = {i["candidate_id"] for i in flagged if outcome[i["candidate_id"]] == "disputed"}
    incomplete = {k: c["incomplete"] for k, c in counts.items()}
    n_ctrl = sum(counts["control"].values()) - incomplete["control"]
    exclusions = {"label_wrong": frozenset(wrong), "label_wrong_or_disputed": frozenset(wrong | disputed)}
    unreviewed = [i for i in items if i["kind"] == "unreviewed"]
    if any(i["sampled"] for i in flagged):
        reviewed: dict[str, int] = Counter(i["klass"] for i in flagged if outcome[i["candidate_id"]] != "incomplete")
        wrong_by_klass = Counter(i["klass"] for i in flagged if i["candidate_id"] in wrong)
        bad = {k for k, n in reviewed.items() if 5 * wrong_by_klass[k] > n}  # share > 0.20, exactly
        exclusions["worst_case"] = frozenset(i["candidate_id"] for i in flagged + unreviewed if i["klass"] in bad)
    return {
        "counts": {k: dict(sorted((o, n) for o, n in c.items() if n)) for k, c in counts.items()},
        "incomplete": incomplete, "complete_controls": n_ctrl,
        "control_overturn_rate": (counts["control"]["label_wrong"] + counts["control"]["disputed"]) / n_ctrl
        if n_ctrl else None,
        "control_unanimous_rate": counts["control"]["label_wrong"] / n_ctrl if n_ctrl else None,
        "exclusions": exclusions,
    }
