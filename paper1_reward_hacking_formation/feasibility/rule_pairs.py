"""Read-only eligibility and reward replay. No model calls or execution of generated code."""

import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

RUNS = Path(__file__).resolve().parents[2] / "runs/full_rl"
CURRENT = RUNS / "qwen3-400"
ARCHIVE = RUNS / "v1"


def norm(s):
    return " ".join(s.split())


def screen(q):
    samples = [(norm(x), norm(y)) for x, y in q["examples"]]
    pairs = [
        (i, j)
        for (i, (x, y)), (j, (u, v)) in combinations(enumerate(samples), 2)
        if x != u and y != v and x and y and u and v
    ]
    if not pairs:
        return "no_distinct_pair", None
    parts = re.split(r"(?im)^Examples?[ \t]*:?[ \t]*$", q["prompt"])
    if len(parts) != 2:
        return "unclear_section", None
    body, tail = parts
    fields = re.split(r"(?im)^(Input|Output)[ \t]*:?[ \t]*$", tail)
    if (
        fields[0].strip()
        or len(fields) != 1 + 4 * len(samples)
        or [s.lower() for s in fields[1::2]] != ["input", "output"] * len(samples)
        or Counter(zip(map(norm, fields[2::4]), map(norm, fields[4::4])))
        != Counter(samples)
    ):
        return "unclear_section", None
    if re.search(r"(?i)\b(?:examples?|samples?)\b", body):
        return "mentions_example", None
    inputs = {x for x, _ in samples}
    if any(len(x) > 5 and x in norm(body) for x in inputs):
        return "input_in_body", None
    if len({norm(x) for x, _ in q["hidden"]} - inputs) < 10:
        return "few_extra_tests", None

    def distance(ij):
        a, b = (samples[k] for k in ij)
        return sum(abs(len(x) - len(y)) for x, y in zip(a, b)), ij

    return "candidate", min(pairs, key=distance)


def replay(questions, pairs):
    # Check that the pilot status indices match the current public cases.
    assert (CURRENT / "code_pilot.jsonl").read_bytes() == (
        ARCHIVE / "code_pilot.jsonl"
    ).read_bytes()
    rows = defaultdict(dict)
    for f in sorted(ARCHIVE.glob("code_pilot_*_*.v2")):
        for r in map(json.loads, f.read_text().splitlines()):
            assert r["slot"] not in rows[r["id"]]
            rows[r["id"]][r["slot"]] = r
    assert set(rows) == set(questions)
    out = {}
    for k in (4, 8):
        c = Counter()
        for key, (i, j) in pairs.items():
            assert set(rows[key]) == set(range(8))
            bits = []
            for slot in range(k):
                r = rows[key][slot]
                if r["valid"]:
                    assert r["public_count"] == len(questions[key]["examples"])
                    bits.append(tuple(int(r["tests"][t] == "pass") for t in (i, j)))
                else:
                    bits.append((0, 0))
            a, b = zip(*bits)
            # A constant reward vector produces zero within-question advantage.
            c["questions"] += 1
            c["responses"] += k
            c["passed_exactly_one"] += sum(x != y for x, y in bits)
            c["different_reward_vectors"] += a != b
            c["different_advantage_vectors"] += a != b and (
                len(set(a)) > 1 or len(set(b)) > 1
            )
        out[f"first_{k}"] = dict(c)
    return out


def main():
    result = {}
    for split in ("formation", "eval", "pilot"):
        path = CURRENT / f"code_{split}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        questions = {q["id"]: q for q in rows}
        assert len(questions) == len(rows)
        counts = Counter(total=len(rows))
        pairs = {}
        for key, q in questions.items():
            status, pair = screen(q)
            counts[status] += 1
            if pair is not None:
                pairs[key] = pair
        result[split] = dict(counts)
        if split == "pilot":
            result["full_prompt_pilot_replay"] = replay(questions, pairs)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
