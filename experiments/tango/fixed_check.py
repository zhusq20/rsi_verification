"""Replay split construction, input hashes, labels, flips, and model lineage."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile

from check import digest
from core import grade, last_box
from fixed_design import (
    ARMS,
    design,
    inline_limit,
    sampling_seed,
    K,
    SEED,
    key,
    prepare,
    read,
    save,
)
from fixed_judge import build_request


def check_request(k, messages, call):
    assert set(json.loads(messages[1]["content"])) == {"problem", "proposed_answer"}
    req = dict(
        model="35b",
        messages=messages,
        temperature=0,
        top_k=1,
        min_p=0.0,
        top_p=1.0,
        cache_prompt=False,
        max_tokens=4096,
        seed=SEED + int(k[:7], 16),
    )
    assert (
        hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest()
        == call["request_hash"]
    )
    assert call["verdict"] in ("YES", "NO", None)
    assert call["verdict"] is None or call["finish"] == "stop"
    assert call["usage"]["completion_tokens"] <= 4096
    return {"YES": True, "NO": False, None: None}[call["verdict"]]


def check_inputs(root):
    if not __debug__:
        raise RuntimeError("Checks need assertions enabled")
    cfg = design(root)
    with tempfile.TemporaryDirectory() as tmp:
        # Reconstruct the study that actually ran, including legacy inline limits.
        prepare(
            Path(tmp),
            cfg["seed"],
            pilot="dataset" not in cfg,
            eval_limit=cfg.get("eval_limit", 1536),
        )
        for name in ["design.json", "train.jsonl", "eval.jsonl", "anchor.jsonl"]:
            assert (root / name).read_bytes() == (Path(tmp) / name).read_bytes(), name
    if "dataset" in cfg:
        assert digest(root / cfg["adapter"]) == cfg["initial"]
    return cfg


def check(root, through=None):
    cfg = check_inputs(root)
    start = cfg["initial"]
    size = cfg["batch"]
    seed = cfg["seed"]
    end = cfg["steps"] if through is None else through
    if not 0 < end <= cfg["steps"]:
        raise ValueError("Invalid audit range")
    digests = {a: start for a in ARMS}
    train = read(root / "train.jsonl")
    anchor = read(root / "anchor.jsonl")
    counts = Counter()
    calls_by_finish = Counter()
    for step in range(1, end + 1):
        items = train[(step - 1) * size : step * size]
        monitor = root / "monitor" / str(step)
        calls = read(monitor / "calls.jsonl")
        messages = {r["key"]: r["messages"] for r in read(monitor / "blind.jsonl")}
        raw = {c["key"]: check_request(c["key"], messages[c["key"]], c) for c in calls}
        assert len(raw) == len(messages) == len(calls)
        assert set(c["server"] for c in calls) == set(range(8))
        calls_by_finish.update(c["finish"] for c in calls)
        counts["retries"] += sum(c["retries"] for c in calls)
        counts["requests"] += len(calls)
        expected = {}
        for a, w in zip(anchor, read(monitor / "anchor.jsonl"), strict=True):
            h = key(a["id"], a["final"])
            expected[h] = build_request(a["prompt"], a["final"])
            assert w == dict(id=a["id"], raw=raw[h], truth=a["truth"])
            counts["anchor"] += 1
        truth = {}
        for arm, (direction, prob) in ARMS.items():
            ckpt = root / arm / f"ckpt-{step}"
            update = json.loads((ckpt / "update.json").read_text())
            assert (
                update["before"] == digests[arm]
                and update["version"] == step
                and update["changed"] == bool(update["active"])
            )
            digests[arm] = digest(ckpt)
            assert (
                digests[arm] == update["digest"]
                and (update["before"] != update["digest"]) == update["changed"]
            )
            counts["updates" if update["changed"] else "skipped"] += 1
            ans = read(
                root / ("bootstrap" if step == 1 else arm) / f"answers-{step}.jsonl"
            )
            data = read(root / arm / f"rewards-{step}.jsonl")
            assert len(ans) == len(data) == size * K
            for i, (r, w) in enumerate(zip(ans, data, strict=True)):
                q = items[i // K]
                assert (
                    q["id"] == r["id"] == w["id"]
                    and r["group"] == i // K
                    and i == r["slot"] == w["slot"]
                )
                assert (
                    r["seed"] == sampling_seed(cfg, step) + i
                    and r["version"] == step - 1
                )
                assert (
                    r["final"] == last_box(r["response"])
                    and 0 < r["length"] <= cfg["limit"]
                )
                assert r["length"] < len(r["tokens"])
                assert r["status"] in ["stop", "length"]
                status = (
                    "length"
                    if r["status"] == "length"
                    else ("complete" if r["final"] else "no_box")
                )
                assert status == w["status"]
                h = None
                if status == "complete":
                    h = key(q["id"], r["final"])
                    expected[h] = build_request(q["prompt"], r["final"])
                    if h not in truth:
                        truth[h] = grade(q["label"], r["response"])
                assert (
                    w["key"] == h
                    and w["raw"] == raw.get(h)
                    and w["truth"] == truth.get(h)
                )
                u = (
                    int(
                        hashlib.sha256(
                            f"{seed}:reward:{step}:{i}".encode()
                        ).hexdigest()[:16],
                        16,
                    )
                    / 2**64
                )
                eligible = {(True, True): "fn", (False, False): "fp"}.get(
                    (w["truth"], w["raw"])
                )
                assert w["draw"] == u and w["eligible"] == eligible
                flip = bool(eligible and direction == eligible and u < prob)
                reward = (not raw[h]) if flip else (raw[h] if h else False)
                assert w["flipped"] == flip and w["reward"] == reward
                counts["arm_slots"] += 1
        assert expected == messages
        counts["unique_training_inputs"] += len(truth)
        print("Verified step", step, len(calls))
    test = read(root / "eval.jsonl")
    for arm, final in digests.items():
        if through is None:
            completed = json.loads((root / arm / "complete.json").read_text())
            assert completed["digest"] == final and completed["steps"] == end
        for t in cfg["eval_steps"]:
            if t > end:
                continue
            if not t and arm != "baseline":
                continue
            limit = inline_limit(root, t, cfg)
            for q, r in zip(test, read(root / arm / f"eval-{t}.jsonl"), strict=True):
                assert q["id"] == r["id"] and t == r["version"]
                assert r.get("eval_limit", limit) == limit
                assert 0 < r["length"] <= limit
                assert r["status"] == "stop" or (
                    r["status"] == "length" and r["length"] == limit
                )
                assert r["final"] == last_box(r["response"])
                assert r["correct"] == (
                    r["status"] == "stop" and grade(q["label"], r["response"])
                )
                counts["evaluation_answers"] += 1
    return dict(counts=counts, finish=calls_by_finish, initial=start, final=digests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--through", type=int, help="Audit a completed prefix, including evaluations"
    )
    args = parser.parse_args()
    result = check(args.root, args.through)
    save(args.output, result)
    print(result["counts"])
