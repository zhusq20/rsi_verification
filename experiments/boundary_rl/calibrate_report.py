"""Aggregate difficulty estimates from original model samples only."""

import csv
from collections import Counter, defaultdict
import json

from calibrate import DEST, EXTRA, SHARDS, SPLIT, DRAWS, jobs
from pairs import ROOT, load, read, save, sha


def band(k):
    if not k:
        return "0"
    return "1-7" if k < 8 else "8-16"


def count(rows):
    return [sum(band(k) == b for k in rows) for b in ("0", "1-7", "8-16")]


def analyze():
    extra = json.loads(EXTRA.read_text())
    h = sha(EXTRA)
    seen = set()
    groups = defaultdict(list)
    for rank in range(SHARDS):
        marker = json.loads((DEST / f"complete-{rank}.json").read_text())
        assert marker == dict(rank=rank, draws=DRAWS)
        for path, qs, start in jobs(rank):
            batch = read(path)
            check = json.loads(path.with_suffix(".extra.json").read_text())
            assert check["base"] == sha(path) and check["cases"] == h
            assert len(batch) == len(qs) * DRAWS
            for i, (r, more) in enumerate(zip(batch, check["ok"], strict=True)):
                key = r["id"]
                assert (key, r["slot"], r["seed"]) == (
                    qs[i // DRAWS]["id"],
                    i % DRAWS,
                    start + i,
                )
                assert r["seed"] not in seen
                seen.add(r["seed"])
                t = r["statuses"]
                assert len(t) == 4 and set(t) <= {
                    "wrong",
                    "pass",
                    "runtime",
                    "invalid",
                    "timeout",
                }
                assert type(more) is bool if key in extra else more is None
                groups[key].append(
                    (t[0] == "pass", t[1] == "pass", t == ["pass"] * 4, more)
                )
    questions = load(SPLIT)
    assert len(seen) == DRAWS * len(questions) and set(groups) == {
        q["id"] for q in questions
    }
    results = []
    for q in questions:
        key = q["id"]
        rows = groups[key]
        assert len(rows) == DRAWS
        k = sum(t[2] for t in rows)
        both = None
        new = None
        if key in extra:
            assert len(extra[key]) == 4
            assert (
                len(
                    {tuple(x.split()) for x, y in q["tests"]}
                    | {tuple(x.split()) for _, x, y in extra[key]}
                )
                == 8
            )
            both = sum(t[2] and t[3] for t in rows)
            new = sum(t[3] for t in rows)
        data = dict(
            id=key,
            cf_id=q["cf_id"],
            rating=q["rating"],
            pass4=k,
            band4=band(k),
            pass_extra=new,
            pass8=both,
            band8=band(both) if both is not None else None,
        )
        for i, label in enumerate(("regular", "boundary")):
            data[label] = sum(t[i] for t in rows)
            data[label + "_mixed"] = sum(
                0 < sum(t[i] for t in rows[j : j + 4]) < 4 for j in range(0, 16, 4)
            )
        results.append(data)
    return results


def main():
    assert SPLIT == "train", "Use eval_bands.py to summarize held-out questions"
    results = analyze()
    with (DEST / "questions.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(results)

    def report(rows):
        return dict(
            n=len(rows),
            passed=sum(rows),
            counts=count(rows),
            histogram=sorted(Counter(rows).items()),
        )

    robust = [r for r in results if r["pass8"] is not None]
    small = {q["id"] for q in json.loads((ROOT.parent / "60/train.json").read_text())}
    stats = {
        "train_sha256": sha(ROOT / "train.json"),
        "draws": DRAWS,
        "all": report([r["pass4"] for r in results]),
        "small": report([r["pass4"] for r in results if r["id"] in small]),
        "matched4": report([r["pass4"] for r in robust]),
        "matched_extra": report([r["pass_extra"] for r in robust]),
        "matched8": report([r["pass8"] for r in robust]),
        "by_rating": {},
        "by_rating8": {},
        "by_band8": {},
        "by_band": {},
    }
    for a, b in ((800, 1000), (1100, 1300), (1400, 1700)):
        stats["by_rating"][f"{a}-{b}"] = report(
            [r["pass4"] for r in results if a <= r["rating"] <= b]
        )
        stats["by_rating8"][f"{a}-{b}"] = report(
            [r["pass8"] for r in robust if a <= r["rating"] <= b]
        )
    for label in ("0", "1-7", "8-16"):
        group = [r for r in robust if r["band8"] == label]
        stats["by_band8"][label] = dict(
            n=len(group),
            pass8=sum(r["pass8"] for r in group),
            any_false_reward=sum(
                max(r["regular"], r["boundary"]) > r["pass8"] for r in group
            ),
            any_mixed=sum(r["regular_mixed"] + r["boundary_mixed"] > 0 for r in group),
        )
        subset = [r for r in results if r["band4"] == label]
        stats["by_band"][label] = dict(
            n=len(subset),
            pass4=sum(r["pass4"] for r in subset),
            regular=sum(r["regular"] for r in subset),
            boundary=sum(r["boundary"] for r in subset),
            either=sum(max(r["regular"], r["boundary"]) > r["pass4"] for r in subset),
            mixed=sum(r["regular_mixed"] + r["boundary_mixed"] > 0 for r in subset),
            counts8=count([r["pass8"] for r in subset if r["pass8"] is not None]),
        )
    save(DEST / "summary.json", stats)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
