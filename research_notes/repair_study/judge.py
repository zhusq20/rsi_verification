"""Build the local blind inputs and audit stored decisions against earlier labels."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CAL = ROOT / "runs/local_judge/math-calibration-v1"


def records(p):
    with p.open() as f:
        yield from map(json.loads, f)


def inputs():
    rows = [
        r
        for p in sorted((CAL / "blind").glob("*.jsonl"))
        for r in records(p)
        if r["id"].endswith(":0")
    ]
    assert len({r["id"] for r in rows}) == len(rows) == 1835
    for r in rows:
        assert not r["messages"][0]["content"] and len(r["messages"]) == 2
        assert set(json.loads(r["messages"][1]["content"])) == {
            "problem",
            "proposed_answer",
        }
    return rows


def collect(run, out):
    import pyarrow.parquet as pq
    from pools import NUMBER, TANGO

    meta = json.loads((run / "settings.json").read_text())
    assert meta["model"] == "4b" and meta["mode"] == "brief" and meta["trials"] == 1
    assert meta["temperature"] == 0 and meta["input_count"] == 1835
    assert meta["max_tokens"] == 1280
    assert (
        meta["prompt_sha256"]
        == "2e3455f2f80ccec344efa56952e6e89898d761935bd380a027dbcaa22c20489a"
    )
    log = list(records(run / "calls.jsonl"))
    calls = {r["id"]: r for r in log}
    assert len(calls) == len(log) and all(r["trial"] == 0 for r in log)
    stats = json.loads((run / "stats.json").read_text())
    assert stats["calls"] == len(log)
    assert stats["invalid"] == sum(r["verdict"] is None for r in log)
    reviewed = {r["id"]: r for r in records(CAL / "joined.jsonl")}
    math = {
        str(r["id"]): r
        for r in pq.read_table(TANGO / "datasets/math7500_train.parquet").to_pylist()
    }
    keys = inputs()
    assert {r["id"] for r in keys} == calls.keys()
    assert {k.split(":")[0] for k in calls} == reviewed.keys()
    rows = []
    for r in keys:
        k = r["id"]
        i = k.split(":")[0]
        label = reviewed[i]
        item = math[i]
        p = json.loads(r["messages"][1]["content"])
        assert p["problem"] == item["extra_info"]["question"].strip()
        ans = item["extra_info"]["answer"]
        m = NUMBER.search(ans)
        numeric = bool(
            m
            and m[1] == item["reward_model"]["ground_truth"]
            and "[asy]" not in p["problem"]
            and ans.count(r"\boxed{") == 1
        )
        rows.append(
            dict(
                id=i,
                level=label["level"],
                subject=label["subject"],
                numeric=int(numeric),
                reviewed=int(label["reviewed_truth"]),
                original=int(label["truth"]),
                judge_4b=calls[k]["verdict"] or "NA",
                judge_35b=label["votes"][0] or "NA",
            )
        )
    rows.sort(key=lambda r: int(r["id"]))
    out.mkdir(parents=True, exist_ok=False)
    with (out / "decisions.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    meta.update(stats)
    meta["calls_sha256"] = hashlib.sha256(
        (run / "calls.jsonl").read_bytes()
    ).hexdigest()
    (out / "settings.json").write_text(json.dumps(meta, indent=2) + "\n")


def tally(rows, model):
    c = Counter()
    for r in rows:
        v = r[model]
        assert v in ("YES", "NO", "NA")
        suffix = "right" if int(r["reviewed"]) else "wrong"
        verdict = {"YES": "accept", "NO": "reject", "NA": "no_verdict"}[v]
        c[verdict + "_" + suffix] += 1
    return {
        k + "_" + s: c[k + "_" + s]
        for s in ("right", "wrong")
        for k in ("accept", "reject", "no_verdict")
    }


def report(directory):
    with (directory / "decisions.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len({r["id"] for r in rows}) == len(rows) == 1835
    result = {}
    for name, subset in [
        ("all", rows),
        ("numeric", [r for r in rows if int(r["numeric"])]),
    ]:
        result[name] = dict(
            n=len(subset),
            brief_4b=tally(subset, "judge_4b"),
            long_35b=tally(subset, "judge_35b"),
            false_accepts_both=sum(
                r["reviewed"] == "0" and r["judge_4b"] == r["judge_35b"] == "YES"
                for r in subset
            ),
        )
    assert result["all"]["long_35b"]["accept_wrong"] == 7
    numeric = [r for r in rows if int(r["numeric"])]
    result["numeric"]["brief_4b_by_level"] = {
        level: tally([r for r in numeric if r["level"] == level], "judge_4b")
        for level in sorted({r["level"] for r in numeric})
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--inputs", type=Path)
    g.add_argument("--collect", type=Path)
    p.add_argument("--out", type=Path, help="New output directory for --collect")
    args = p.parse_args()
    if bool(args.collect) != bool(args.out):
        p.error("Use --collect and --out together")
    if args.inputs:
        with args.inputs.open("x") as f:
            for row in inputs():
                print(json.dumps(row), file=f)
    else:
        if args.collect:
            collect(args.collect, args.out)
        report(args.out or HERE)
