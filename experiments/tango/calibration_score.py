"""Check blind inputs and report errors, abstentions and reproducibility."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from scipy.stats import beta
from calibration_blind import collect, eligibility, entries, read
from local_judge import make_messages


def rate(k, n):
    """Exact binomial intervals. Use only one first draw per original question."""
    if not n:
        return {"count": k, "n": n, "rate": None}

    def upper(q):
        return float(beta.ppf(q, k + 1, n - k)) if k < n else 1.0

    return dict(
        count=k,
        n=n,
        rate=k / n,
        interval95=[float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0, upper(0.975)],
        upper95=upper(0.95),
    )


def confusion(rows):
    c = Counter((r["truth"], r["votes"][0]) for r in rows)
    tp, fn, pos_na = [c[True, k] for k in ("YES", "NO", None)]
    fp, tn, neg_na = [c[False, k] for k in ("YES", "NO", None)]
    wrong, right = fp + tn + neg_na, tp + fn + pos_na
    valid = tp + tn + fp + fn
    return dict(
        n=len(rows),
        right=right,
        wrong=wrong,
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        missing_right=pos_na,
        missing_wrong=neg_na,
        fpr_among_decisions=rate(fp, fp + tn),
        fnr_among_decisions=rate(fn, tp + fn),
        fp_per_wrong=rate(fp, wrong),
        fn_per_right=rate(fn, right),
        no_verdict_per_wrong=rate(neg_na, wrong),
        no_verdict_per_right=rate(pos_na, right),
        fnr_if_unjudged_rejected=rate(fn + pos_na, right),
        coverage=rate(valid, len(rows)),
        disagreement_among_decisions=rate(fp + fn, valid),
        wrong_among_accepted=rate(fp, tp + fp),
        right_among_rejected=rate(fn, tn + fn),
    )


def stability(rows):
    vs = [r["votes"] for r in rows if len(r["votes"]) == 3]
    valid = [v for v in vs if None not in v]
    return dict(
        n=len(vs),
        complete=len(valid),
        yes_no_flips_complete=rate(sum(len(set(v)) > 1 for v in valid), len(valid)),
        yes_no_flips_any=rate(sum("YES" in v and "NO" in v for v in vs), len(vs)),
        any_status_changed=rate(sum(len(set(v)) > 1 for v in vs), len(vs)),
        some_but_not_all_missing=sum(0 < v.count(None) < 3 for v in vs),
        all_missing=sum(all(x is None for x in v) for v in vs),
        always_wrong=sum(
            all(x == ("NO" if r["truth"] else "YES") for x in r["votes"])
            for r in rows
            if len(r["votes"]) == 3
        ),
    )


def checked_votes(root, data):
    votes = defaultdict(dict)
    stats = []
    for i, group in enumerate(entries(data)):
        if read(root / f"blind/{i}.jsonl") != group:
            raise ValueError(f"Blind inputs changed in shard {i}")
        path = root / "calls" / str(i)
        cfg = json.loads((path / "settings.json").read_text())
        expected = dict(
            model="35b",
            mode="verify",
            max_tokens=4096,
            temperature=0,
            top_p=1.0,
            top_k=1,
            min_p=0.0,
            cache_prompt=False,
            trials=1,
            concurrency=48,
        )
        if not all(cfg[k] == v for k, v in expected.items()):
            raise ValueError("Unexpected judge configuration")
        messages = {g["id"]: make_messages(g["messages"], "verify", {}) for g in group}
        if (
            hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()
            != cfg["prompt_sha256"]
        ):
            raise ValueError("Prompt mismatch")
        rows = read(path / "calls.jsonl")
        dv = read(path / "decisions.jsonl")
        decisions = {r["id"]: r["verdicts"] for r in dv}
        if (
            len(dv) != len(rows)
            or len(rows) != len(group)
            or {r["id"] for r in rows} != set(messages)
            or set(decisions) != set(messages)
        ):
            raise ValueError("Missing calls")
        log = json.loads((path / "stats.json").read_text())
        if log["calls"] != len(rows) or log["invalid"] != sum(
            r["verdict"] is None for r in rows
        ):
            raise ValueError("Totals mismatch")
        stats.append(log)
        for r in rows:
            qid, trial = r["id"].split(":")
            v = r["verdict"]
            if (
                v not in ("YES", "NO", None)
                or r["trial"] != 0
                or decisions[r["id"]] != [v]
            ):
                raise ValueError("Malformed verdict")
            if r["finish"] != "stop" and v is not None:
                raise ValueError("Truncated verdict")
            if int(trial) in votes[qid]:
                raise ValueError("Duplicate trial")
            votes[qid][int(trial)] = dict(
                vote=v,
                finish=r["finish"],
                server=i,
                generated=r["usage"]["completion_tokens"],
                prompt=r["usage"]["prompt_tokens"],
            )
    return votes, stats


def export_csv(path, data, joined):
    by_id = {r["id"]: r for r in joined}
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "question_id",
                "level",
                "subject",
                "solver_status",
                "rule_correct",
                "reviewed_correct",
                "first",
                "repeat_1",
                "repeat_2",
                "first_finish",
            ]
        )
        for sample in data:
            fields = [
                sample["id"],
                sample["level"],
                sample["subject"],
                eligibility(sample),
            ]
            row = by_id.get(sample["id"])
            if row is None:
                writer.writerow(fields + [""] * 6)
                continue
            votes = [v or "NO_VERDICT" for v in row["votes"]]
            writer.writerow(
                fields
                + [
                    int(row["truth"]),
                    int(row["reviewed_truth"]) if "reviewed_truth" in row else "",
                ]
                + votes
                + [""] * (3 - len(votes))
                + [row["records"][0]["finish"]]
            )


def report(root, review_path=None, csv_path=None):
    data = collect(root)
    valid = [r for r in data if eligibility(r) == "valid"]
    grades = [
        r for file in sorted((root / "rule").glob("solver-*.jsonl")) for r in read(file)
    ]
    labels = {r["id"]: r for r in grades}
    result, stats = checked_votes(root, data)
    if (
        len(grades) != len(valid)
        or set(labels) != set(result)
        or set(labels) != {r["id"] for r in valid}
    ):
        raise ValueError("Incomplete label coverage")
    joined = []
    for row in valid:
        qid = row["id"]
        records = [result[qid][i] for i in range(len(result[qid]))]
        if len(records) not in [1, 3] or len({v["server"] for v in records}) != len(
            records
        ):
            raise ValueError("Incorrect replication schedule")
        joined.append(
            dict(
                id=qid,
                subject=row["subject"],
                level=row["level"],
                truth=labels[qid]["correct"],
                exact=labels[qid]["exact"],
                votes=[r["vote"] for r in records],
                records=records,
            )
        )
    if sum(len(r["votes"]) == 3 for r in joined) != 256:
        raise ValueError("Wrong repeat sample size")
    dist = Counter(eligibility(r) for r in data)
    summary = dict(
        solver=dict(
            n=len(data),
            counts=dict(dist),
            total_right=sum(r["truth"] for r in joined),
            truncated_with_box=sum(
                r["status"] == "truncated" and bool(r["final"]) for r in data
            ),
            rule_parse_missing=sum(
                not r["parse_reference"] or not r["parse_answer"] for r in grades
            ),
        ),
        primary=confusion(joined),
        repeat=stability(joined),
        calls=sum(s["calls"] for s in stats),
        no_verdict_finish=dict(
            Counter(r["records"][0]["finish"] for r in joined if r["votes"][0] is None)
        ),
        completion_tokens_primary=sum(r["records"][0]["generated"] for r in joined),
        max_prompt_tokens=max(r["records"][0]["prompt"] for r in joined),
        elapsed_seconds_by_worker=[s["elapsed_s"] for s in stats],
    )
    for field in ("level", "subject"):
        summary[field] = {}
        for k in sorted({r[field] for r in data}):
            group = [r for r in joined if r[field] == k]
            summary[field][k] = dict(
                drawn=sum(r[field] == k for r in data), **confusion(group)
            )
    if review_path:
        changes = json.loads(review_path.read_text())
        checksum = root / "review.sha256"
        review_hash = hashlib.sha256(review_path.read_bytes()).hexdigest()
        if checksum.exists() and checksum.read_text().split()[0] != review_hash:
            raise ValueError("Label review has changed")
        if any(
            k not in labels
            or type(v["correct"]) is not bool
            or v["correct"] == labels[k]["correct"]
            for k, v in changes.items()
        ):
            raise ValueError("Reviewed candidates do not match the original labels")
        adjusted = []
        for row in joined:
            row["reviewed_truth"] = (
                changes[row["id"]]["correct"] if row["id"] in changes else row["truth"]
            )
            adjusted.append(dict(row, truth=row["reviewed_truth"]))
        summary["review"] = dict(
            n=len(changes),
            sha256=review_hash,
            adjusted=confusion(adjusted),
            repeat=stability(adjusted),
            decisions_on_changed=confusion([r for r in adjusted if r["id"] in changes]),
            by_level={
                k: confusion([r for r in adjusted if r["level"] == k])
                for k in summary["level"]
            },
        )
    (root / "joined.jsonl").write_text("".join(json.dumps(r) + "\n" for r in joined))
    if csv_path:
        export_csv(csv_path, data, joined)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--csv", type=Path)
    p.add_argument("--review", type=Path, help="Optional independent label corrections")
    args = p.parse_args()
    print(json.dumps(report(args.root, args.review, args.csv), indent=2))
