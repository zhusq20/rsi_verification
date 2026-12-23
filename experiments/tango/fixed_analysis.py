"""Summarize completed frozen-judge steps. Training decisions are never rewritten."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from fixed_design import ARMS, K, SEED, design, read, key, intervene, evaluation_source
from fixed_judge import metrics


def table(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def paired(a, b):
    """Resample held-out questions in pairs, conditional on both trained policies."""
    diff = np.asarray(a, dtype=int) - np.asarray(b, dtype=int)
    wins, losses = int(sum(diff > 0)), int(sum(diff < 0))
    # Multinomial counts exactly reproduce a paired empirical bootstrap of the mean.
    n = len(diff)
    draws = np.random.default_rng(SEED).multinomial(
        n, [wins / n, losses / n, 1 - (wins + losses) / n], size=50000
    )
    lo, hi = np.percentile(100 * (draws[:, 0] - draws[:, 1]) / n, [2.5, 97.5])
    return dict(
        wins=wins,
        losses=losses,
        delta_pp=100 * (wins - losses) / n,
        low_pp=lo,
        high_pp=hi,
        p_exact=binomtest(wins, wins + losses).pvalue if wins + losses else 1.0,
    )


def evaluation(root, complete, fixes, *, archived=False):
    tests = read(root / "eval.jsonl")
    source = root if archived else evaluation_source(root)
    results = []
    seen = set()
    for t in design(root)["eval_steps"]:
        if (
            source != root
            and not complete
            and t
            and not all((source / arm / f"eval-{t}.jsonl").is_file() for arm in ARMS)
        ):
            continue
        reference = None
        reviewed_reference = None
        for arm in ARMS:
            p = source / (arm if t else "baseline") / f"eval-{t}.jsonl"
            if not complete and not p.exists():
                continue
            rows = read(p)
            assert [r["id"] for r in rows] == [q["id"] for q in tests]
            assert all(r["version"] == t for r in rows)
            outcomes = [r["correct"] for r in rows]
            reviewed = []
            for q, r in zip(tests, rows, strict=True):
                h = key(r["id"], r["final"])
                if r["status"] == "stop" and h in fixes:
                    f = fixes[h]
                    assert (
                        f["original"] == r["correct"]
                        and f["label"] == q["label"]
                        and f["answer"] == r["final"]
                    )
                    reviewed.append(f["truth"])
                    seen.add(h)
                else:
                    reviewed.append(r["correct"])
            if arm == "baseline":
                reference = outcomes
                reviewed_reference = reviewed
            if reference is None:
                continue
            results.append(
                dict(
                    arm=arm,
                    step=t,
                    n=len(rows),
                    correct=sum(outcomes),
                    accuracy=sum(outcomes) / len(rows),
                    truncated=sum(r["status"] == "length" for r in rows),
                    no_box=sum(r["status"] == "stop" and not r["final"] for r in rows),
                    mean_tokens=np.mean([r["length"] for r in rows]),
                    **paired(outcomes, reference),
                    review_correct=sum(reviewed),
                    review_accuracy=sum(reviewed) / len(rows),
                    review_delta_pp=100
                    * (sum(reviewed) - sum(reviewed_reference))
                    / len(rows),
                )
            )
    if complete:
        assert seen == set(fixes)
    return results


def signals(rows):
    """Compare the injected and unchanged binary rewards on precisely the same rollouts."""
    stats = dict(
        groups=0,
        used=0,
        active=0,
        unmodified_active_groups=0,
        active_groups=0,
        gained_groups=0,
        lost_groups=0,
        changed_groups=0,
        flips_used=0,
        gained_all_correct=0,
        gained_no_correct=0,
        split_identical_answer=0,
        mixed_decided=0,
        correct_higher_raw=0,
        correct_higher_reward=0,
        mixed_loss_of_preference=0,
    )
    for i in range(0, len(rows), K):
        kept = [w for w in rows[i : i + K] if w["reward"] is not None]
        if len(kept) < 2:
            continue
        raw = [w["raw"] if w["status"] == "complete" else False for w in kept]
        actual = [w["reward"] for w in kept]
        before = len(set(raw)) > 1
        after = len(set(actual)) > 1
        stats["groups"] += 1
        stats["used"] += len(kept)
        stats["active"] += len(kept) * after
        stats["unmodified_active_groups"] += before
        stats["active_groups"] += after
        stats["gained_groups"] += after and not before
        stats["lost_groups"] += before and not after
        stats["changed_groups"] += (after or before) and actual != raw
        stats["flips_used"] += sum(r["flipped"] for r in kept)
        if after and not before:
            stats["gained_all_correct"] += all(w["reviewed"] is True for w in kept)
            stats["gained_no_correct"] += not any(w["reviewed"] is True for w in kept)
        by_key = {}
        for w in kept:
            if w["key"] is not None:
                by_key.setdefault(w["key"], set()).add(w["reward"])
        stats["split_identical_answer"] += any(
            len(values) > 1 for values in by_key.values()
        )
        good = [w for w in kept if w["reviewed"] is True]
        bad = [w for w in kept if w["reviewed"] is False]
        if good and bad:
            stats["mixed_decided"] += 1
            higher = {}
            for field in ("raw", "reward"):
                higher[field] = sum(w[field] for w in good) * len(bad) > sum(
                    w[field] for w in bad
                ) * len(good)
                stats["correct_higher_" + field] += higher[field]
            stats["mixed_loss_of_preference"] += higher["raw"] and not higher["reward"]
    return stats


def counts(rows, arm, t):
    out = dict(
        arm=arm,
        step=t,
        n=len(rows),
        eligible_fp=sum(w["eligible"] == "fp" for w in rows),
        eligible_fn=sum(w["eligible"] == "fn" for w in rows),
        flips=sum(w["flipped"] for w in rows),
        solver_correct=sum(w["truth"] is True for w in rows),
        reward_ones=sum(w["reward"] is True for w in rows),
        **signals(rows),
        different_flips_if_reviewed=sum(w["would_change"] for w in rows),
    )
    for label in ["rule", "review"]:
        labeled = (
            rows if label == "rule" else [dict(w, truth=w["reviewed"]) for w in rows]
        )
        for field in ["raw", "reward"]:
            for k, v in metrics(labeled, field).items():
                out[f"{label}_{field}_{k}"] = v
    return out


def collect(root, out, complete):
    out.mkdir(exist_ok=True, parents=True)
    file = out / "review.json"
    fixes = json.loads(file.read_text()) if file.exists() else {}
    by_arm = {a: [] for a in ARMS}
    steps, panels, unique, decisions = [], [], [], []
    first = {}
    questions = {r["id"]: r for r in read(root / "train.jsonl")}
    cfg = design(root)
    for t in range(1, cfg["steps"] + 1):
        monitor = root / "monitor" / str(t)
        if not complete and not (monitor / "done.json").exists():
            break
        done = json.loads((monitor / "done.json").read_text())
        anchor = read(monitor / "anchor.jsonl")
        if t == 1:
            first = {r["id"]: r["raw"] for r in anchor}
        panels.append(
            dict(
                step=t,
                n=len(anchor),
                changed_vs_first=sum(r["raw"] != first[r["id"]] for r in anchor),
                **metrics(anchor, "raw"),
            )
        )
        distinct = {}
        for arm in ARMS:
            rows = read(root / arm / f"rewards-{t}.jsonl")
            ans = read(root / ("bootstrap" if t == 1 else arm) / f"answers-{t}.jsonl")
            assert len(rows) == len(ans) == cfg["batch"] * K
            for w, r in zip(rows, ans, strict=True):
                k = w["key"]
                w["reviewed"] = fixes[k]["truth"] if k in fixes else w["truth"]
                replay = intervene(
                    arm, t, w["slot"], w["reviewed"], w["raw"], cfg["seed"]
                )
                w["would_change"] = replay["flipped"] != w["flipped"]
                if not k:
                    continue
                assert k == key(r["id"], r["final"])
                if k in fixes:
                    f = fixes[k]
                    assert (
                        f["original"] == w["truth"]
                        and f["answer"] == r["final"]
                        and f["label"] == questions[r["id"]]["label"]
                    )
                if k not in distinct:
                    distinct[k] = dict(
                        step=t,
                        key=k,
                        id=r["id"],
                        label=questions[r["id"]]["label"],
                        answer=r["final"],
                        truth=w["truth"],
                        reviewed=w["reviewed"],
                        raw=w["raw"],
                        occurrences=0,
                        flips=0,
                    )
                d = distinct[k]
                assert d["raw"] == w["raw"] and d["truth"] == w["truth"]
                d["occurrences"] += 1
                d["flips"] += w["flipped"]
            row = counts(rows, arm, t)
            stats = done["arms"][arm]
            assert (
                metrics(rows, "raw") == stats["judge"]
                and metrics(rows, "reward") == stats["actual"]
            )
            assert all(
                row[k] == stats[k]
                for k in (
                    "solver_correct",
                    "flips",
                    "eligible_fp",
                    "eligible_fn",
                    "reward_ones",
                )
            )
            path = root / arm / f"ckpt-{t}/update.json"
            if complete or path.exists():
                update = json.loads(path.read_text())
                assert all(row[k] == update[k] for k in ("active", "used", "groups"))
            by_arm[arm].extend(rows)
            steps.append(row)
        assert len(distinct) + len(anchor) == done["requests"]
        decisions.extend(distinct.values())
        unique.append(unique_stats(t, list(distinct.values())))
    if not steps:
        return
    if complete:
        assert set(fixes) <= {w["key"] for w in decisions}
    table(out / "step.csv", steps)
    table(out / "arms.csv", [counts(rows, a, "all") for a, rows in by_arm.items()])
    table(out / "anchors.csv", panels)
    table(out / "inputs.csv", decisions)
    if "dataset" in cfg:
        table(
            out / "disagreements.csv",
            [
                dict(
                    step=r["step"],
                    id=r["id"],
                    source=questions[r["id"]]["source"],
                    question=questions[r["id"]]["prompt"],
                    reference=r["label"],
                    proposed_answer=r["answer"],
                    rule_accept=r["truth"],
                    judge_accept=r["raw"],
                    arm_slots=r["occurrences"],
                    sampled_answers=r["occurrences"] // len(ARMS)
                    if r["step"] == 1
                    else r["occurrences"],
                )
                for r in decisions
                if r["raw"] is not None and r["truth"] != r["raw"]
            ],
        )
    table(out / "distinct.csv", unique + [unique_stats("all", decisions)])
    eval_file = out / "eval_review.json"
    eval_fixes = json.loads(eval_file.read_text()) if eval_file.exists() else {}
    table(out / "eval.csv", evaluation(root, complete, eval_fixes))
    print(
        "Steps",
        len(panels),
        "unique training inputs",
        len(decisions),
        "reviewed changes",
        len(fixes),
    )


def unique_stats(step, rows):
    m = dict(step=step, n=len(rows))
    for label in ["rule", "review"]:
        labeled = (
            rows if label == "rule" else [dict(w, truth=w["reviewed"]) for w in rows]
        )
        for k, v in metrics(labeled, "raw").items():
            m[f"{label}_{k}"] = v
    return m


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--complete", action="store_true")
    args = p.parse_args()
    collect(args.root, args.out, args.complete)
