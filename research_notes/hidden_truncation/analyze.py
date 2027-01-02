"""Read frozen rollout records only. Never run model-written programs or query a verifier."""

import argparse
import csv
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

try:
    from orjson import loads
except ImportError:
    from json import loads

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "runs/full_rl"
MAIN = ROOT / "hidden-confirm-zero-01"
DEPTH = ROOT / "verification-depth-01"
BASE = ROOT / "feedback-01"
STOPS = (151643, 151645)
FENCE = chr(96) * 3
OUTPUT = re.compile(r"^(?:print\s*\(|(?:sys\.)?stdout\.write\s*\()")


def base_difficulty(seed):
    """Use historical P2 release-model answers, before any of the compared updates."""
    masks = defaultdict(dict)
    for f in (BASE / str(seed) / "base/evaluation").glob("train-*.jsonl"):
        for line in f.read_bytes().splitlines():
            r = loads(line)
            assert r["slot"] not in masks[r["id"]] and len(r["mask"]) == 10
            masks[r["id"]][r["slot"]] = r["mask"]
    assert len(masks) == 512 and all(len(v) == 16 for v in masks.values())
    return {k: sum(m == "1" * 10 for m in v.values()) for k, v in masks.items()}


def repeated_tail(tokens):
    """Count complete consecutive 8-token spans already present in the last 512 tokens."""
    tail = tokens[-512:]
    unique = {tuple(tail[i : i + 8]) for i in range(len(tail) - 7)}
    return len(tail) - 7 - len(unique)


def features(text):
    # The last generated line may be incomplete. Ignore it for all line-based tests.
    lines = [line.strip() for line in text.split("\n")[:-1] if line.strip()]
    tail = lines[-20:]
    comments = [line for line in lines if line.startswith("#")]
    counts = Counter(c for c in comments if len(c) >= 16)
    repeat = max(counts.values(), default=0)
    n = sum(line.startswith("#") for line in tail)
    again = sum(v - 1 for v in counts.values())
    return {
        "starts_code": int(text.lstrip().startswith(FENCE)),
        "one_fence": int(text.count(FENCE) == 1),
        "output": int(any(OUTPUT.match(x) for x in lines)),
        "n_lines": len(lines),
        "n_comments": len(comments),
        "comment_tail": int(len(tail) == 20 and n >= 16),
        "all_comment_tail": int(len(tail) == n == 20),
        "repeat": repeat,
        "extra_copies": again,
        "distinct_comments": len(counts),
        "revision": int(
            any(
                re.search(
                    r"\b(?:incorrect|not (?:correct|right)|won't work|wrong|mistake)\b",
                    c,
                    re.I,
                )
                for c in comments
            )
        ),
        "repeat_tail": int(len(tail) == 20 and n >= 16 and repeat >= 4),
    }


def load_rows(arm, seed, last):
    order = loads((MAIN / f"order-{seed}.json").read_bytes())
    difficulty = base_difficulty(seed)
    source = DEPTH if arm in ("sequential1", "sequential2", "sequential8") else MAIN
    path = source / str(seed) / arm
    plan = hashlib.sha256((source / "plan.json").read_bytes()).hexdigest()
    for step in range(1, last + 1):
        raw = (path / f"batch-{step}.json").read_bytes()
        stats = loads((path / f"step-{step}.json").read_bytes())
        assert hashlib.sha256(raw).hexdigest() == stats["batch_sha"]
        data = loads(raw)
        for obj in (data, stats):
            assert (obj["arm"], obj["seed"], obj["step"], obj["plan"]) == (
                arm,
                seed,
                step,
                plan,
            )
        rows, dec = data["rows"], data["decision"]
        assert len(rows) == 128 and dec["calls"] <= 128
        assert sum(not r["stopped"] for r in rows) == stats["truncated"]
        assert sum(r["adv"] > 0 for r in rows) == stats["positive"]
        trail = [[] for _ in rows]
        for idx, test, ok in dec["trail"]:
            trail[idx].append(ok)
        for g in range(32):
            group = rows[g * 4 : g * 4 + 4]
            tests = trail[g * 4 : g * 4 + 4]
            first_pass = sum(x[0] for x in tests if x)
            queried = sum(bool(x) for x in tests)
            unfinished = any(0 < len(x) < 4 and all(x) for x in tests)
            used = any(r["adv"] > 0 for r in group)
            assert queried >= {"confirm4": 3, "rotate": 4}.get(arm, 0)
            assert not used or first_pass > 0
            for slot, row in enumerate(group):
                i = g * 4 + slot
                q, t, adv = row["id"], row["tokens"], row["adv"]
                assert (q, row["slot"], row["seed"]) == (
                    order[(step - 1) * 32 + g],
                    slot,
                    seed * 1000000 + 128 * step + i,
                )
                cut = not row["stopped"]
                assert cut == (t[-1] not in STOPS) and len(t) <= 2048
                if cut:
                    assert (
                        len(t) == 2048
                        and not row["valid"]
                        and adv <= 0
                        and not any(trail[i])
                    )
                yield {
                    "arm": arm,
                    "seed": seed,
                    "step": step,
                    "qid": q,
                    "slot": slot,
                    "base_pass": difficulty[q],
                    "length": len(t),
                    "cut": int(cut),
                    "checked": int(bool(trail[i])),
                    "group_used": int(used),
                    "first_pass": first_pass,
                    "queried": queried,
                    "neg": int(adv < 0),
                    "pos": int(adv > 0),
                    "pending": int(unfinished),
                    "dup8": repeated_tail(t) if cut else -1,
                    "valid": int(row["valid"]),
                    **features(row["response"]),
                }


def summarize(path):
    counts = defaultdict(Counter)
    with path.open(newline="") as f:
        for raw in csv.DictReader(f):
            r = {k: int(v) for k, v in raw.items() if k not in ("arm", "qid")}
            periods = ["all"]
            if r["step"] <= 112:
                periods.append("1-112")
            if r["seed"] == 42 and raw["arm"] in ("confirm4", "rotate"):
                if r["step"] <= 80:
                    periods.append("1-80")
                if r["step"] > 680:
                    periods.append("681-760")
                periods.append("base_zero" if not r["base_pass"] else "base_some")
            for period in periods:
                c = counts[raw["arm"], r["seed"], period]
                c["answers"] += 1
                c["tokens"] += r["length"]
                c["cut"] += r["cut"]
                if r["cut"]:
                    for key in (
                        "neg",
                        "pos",
                        "group_used",
                        "checked",
                        "one_fence",
                        "comment_tail",
                        "all_comment_tail",
                        "repeat_tail",
                    ):
                        c["cut_" + key] += r[key]
                    c["cut_high_repeat"] += int(r["dup8"] >= 253)
                    c["cut_comment_less_repeat"] += int(
                        r["comment_tail"] and r["dup8"] < 253
                    )
                    c["cut_first_pass_in_group"] += int(r["first_pass"] > 0)
                    c["cut_no_pair_pending"] += int(
                        r["first_pass"] > 0 and not r["group_used"] and r["pending"]
                    )
    fields = list(next(iter(counts.values())))
    with (HERE / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["arm", "seed", "window", *fields])
        for key, c in counts.items():
            writer.writerow([*key, *(c[k] for k in fields)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache",
        type=Path,
        required=True,
        help="Local CSV of row features without code",
    )
    parser.add_argument(
        "--reuse", action="store_true", help="Only summarize the existing cache"
    )
    args = parser.parse_args()
    if args.reuse:
        summarize(args.cache)
        return
    runs = [
        (42, "confirm4", 760),
        (42, "rotate", 760),
        (137, "confirm4", 128),
        (42, "sequential1", 176),
        (42, "sequential8", 112),
    ]
    with args.cache.open("w", newline="") as f:
        writer = None
        for seed, arm, last in runs:
            for row in load_rows(arm, seed, last):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
            print(seed, arm, last, flush=True)
    summarize(args.cache)


if __name__ == "__main__":
    main()
