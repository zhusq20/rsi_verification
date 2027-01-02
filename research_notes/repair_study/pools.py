"""Size candidate pools before human review. Run in rsi_verification, no model calls."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
TANGO = ROOT / "runs/tango"
TEST = ROOT / "data/upstream/math_lighteval/test-00000-of-00001.parquet"
TOKENIZER = ROOT / "data/models/Qwen3-1.7B/tokenizer.json"
ARCHIVES = (
    ".",
    "baseline-01",
    "baseline-02",
    "baseline-03",
    "fixed-judge-01",
    "native-preflight",
    "paper-baseline-01",
    "paper-baseline-02",
    "paper-smoke-01",
    "paper-smoke-02",
    "fixed-judge-eurus-02/seed-42",
)
# One boxed numeric result in the full solution is only a screening criterion.
NUMBER = re.compile(r"\\boxed\{(-?(?:\d+(?:\.\d+)?|\\[dt]?frac\{\d+\}\{\d+\}))\}")
REVIEW = re.compile(
    r"any (?:of|one|such|correct|valid|answer|solution|possible|suitable|order)|"
    r"multiple (?:correct|valid|possible|answers|solutions)|several (?:solutions|answers|possible)|"
    r"any.{0,30}(?:order|suitable|them)|absolute or relative|relative or absolute|precision|error (?:of|does)",
    re.I,
)


def key(t):
    return "".join(t.split())


def prompts(path):
    with path.open() as f:
        return {key(row["prompt"]) for row in map(json.loads, f)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def math_pools():
    train_file = TANGO / "datasets/math7500_train.parquet"
    train = pq.read_table(train_file).to_pylist()
    test = pq.read_table(TEST).to_pylist()
    assert len(train) == 7500 and len(test) == 5000
    assert (
        sha(TEST) == "7dca8d6e41af88ecf82f2b5f36eb5530e083aaaa86ee325f62bd5c31535178c6"
    )
    old = prompts(ROOT / "runs/local_judge/math-calibration-v1/questions.jsonl")
    for name in ARCHIVES:
        old.update(prompts(TANGO / name / "train.jsonl"))
    math500 = prompts(TANGO / ARCHIVES[-1] / "eval.jsonl")
    train_keys = [key(r["extra_info"]["question"]) for r in train]
    test_keys = [key(r["problem"]) for r in test]
    shared = set(train_keys) & set(test_keys)
    duplicates = {q for q, n in Counter(train_keys + test_keys).items() if n > 1}
    blocked = old | math500 | duplicates
    result = dict(
        train_file_sha256=sha(train_file),
        test_file_sha256=sha(TEST),
        shared_train_test=len(shared),
        test_in_math500=len(set(test_keys) & math500),
    )
    for split, rows, keys in (("train", train, train_keys), ("test", test, test_keys)):
        counts = Counter()
        for r, q in zip(rows, keys, strict=True):
            if q in blocked:
                continue
            counts["unused_unique"] += 1
            solution = r["extra_info"]["answer"] if split == "train" else r["solution"]
            if "[asy]" in q or solution.count(r"\boxed{") != 1:
                continue
            match = NUMBER.search(solution)
            if not match:
                continue
            if split == "train" and match[1] != r["reward_model"]["ground_truth"]:
                counts["numeric_but_reference_differs"] += 1
                continue
            counts["numeric_candidates"] += 1
        result[split] = counts
    return result


def text(t):
    return " ".join(t.split())


def clean_examples(r):
    """Repair a trailing heading only when both sample boundaries are in the prompt."""
    samples = list(zip(r["example_input"], r["example_output"], strict=True))
    if not any(x.rstrip().endswith("\nSAMPLE") for x, _ in samples):
        return samples, "original"
    q = text(r["question"])
    fixed = []
    for x, y in samples:
        if not x.rstrip().endswith("\nSAMPLE"):
            fixed.append((x, y))
            continue
        value = x.rstrip().removesuffix("SAMPLE").rstrip() + "\n"
        if (
            not value.strip()
            or f"SAMPLE INPUT {text(value)} SAMPLE OUTPUT {text(y)}" not in q
        ):
            return samples, "uncertain"
        fixed.append((value, y))
    return list(dict.fromkeys(fixed)), "recovered"


def code_pool(split, tok):
    path = (
        ROOT
        / "data/upstream/cure"
        / ("CodeContests_train.json" if split == "train" else "CodeContests.json")
    )
    rows = json.loads(path.read_bytes())
    counts = Counter()
    keys = set()
    minimum = 10 if split == "train" else 1
    for r in rows:
        assert r["exe_method"] == "stdin"
        if any(
            not r[k + "_input"]
            or len(r[k + "_input"]) != len(r[k + "_output"])
            or not all(s.strip() for s in r[k + "_input"] + r[k + "_output"])
            for k in ("test", "example")
        ):
            continue
        if (
            len(set(map(text, r["test_input"])) - set(map(text, r["example_input"])))
            < minimum
        ):
            continue
        counts["structural_candidates"] += 1
        examples, status = clean_examples(r)
        counts[status] += 1
        if status == "uncertain":
            continue
        q = text(r["question"])
        extra = {text(x) for x in r["test_input"]} - {text(x) for x, _ in examples}
        # These are prompts to review, not proof of a defective checker or a leak.
        flags = {
            "check_sample_text": any(text(s) not in q for p in examples for s in p),
            "check_extra_inputs": len(extra) < minimum
            or any(len(s) > 5 and s in q for s in extra),
            "check_output_rules": bool(REVIEW.search(q)),
            "check_prompt_budget": len(tok.encode(r["question"]).ids) > 1900,
        }
        counts.update(flags)
        if not any(flags.values()):
            counts["unflagged_candidates"] += 1
        keys.add(key(r["question"]))
    assert len(keys) == counts["recovered"] + counts["original"]
    return {"sha256": sha(path), **counts}, keys


if __name__ == "__main__":
    tok = Tokenizer.from_file(str(TOKENIZER))
    train, a = code_pool("train", tok)
    test, b = code_pool("test", tok)
    print(
        json.dumps(
            dict(
                math=math_pools(),
                code=dict(
                    train=train,
                    test=test,
                    shared_train_test=len(a & b),
                    tokenizer_sha256=sha(TOKENIZER),
                ),
            ),
            indent=2,
        )
    )
