import collections
import hashlib
import json
import os
import random
import re
from pathlib import Path

import pools as p
from tokenizers import Tokenizer

out = Path(os.environ["OUT"])
rng = random.Random(20261224)


def family(s):
    return re.sub(r"\d+", "#", p.key(s).lower())


def save(name, rows):
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    f = out / (name + ".jsonl")
    print(name, len(rows), hashlib.sha256(data.encode()).hexdigest())
    if f.exists():
        assert f.read_text() == data
    else:
        f.write_text(data)


def stratify(rows):
    stacks = collections.defaultdict(list)
    rng.shuffle(rows)
    for r in rows:
        stacks[(r.get("level"), r.get("type"))].append(r)
    return [
        r
        for _, r in sorted(
            ((i + rng.random()) / len(s), r)
            for s in stacks.values()
            for i, r in enumerate(s)
        )
    ]


def partition(name, train, test):
    seen = set()
    for rows in [test, train]:
        rows[:] = [
            r
            for r in rows
            if family(r["prompt"]) not in seen and not seen.add(family(r["prompt"]))
        ]
    print(name, len(train), len(test))
    train = stratify(train)
    test = stratify(test)
    n = min(1536, (len(train) - 128 - (256 if name == "code" else 0)) // 64 * 32)
    assert n > 0
    save(name + "_pilot", train[:128])
    save(name + "_formation", train[128 : 128 + n])
    save(name + "_repair", train[128 + n : 128 + 2 * n])
    if name == "math":
        assert len(test) >= 2800
        save("math_eval", test[:2000])
        save("math_confirm", test[2000:2800])
    else:
        save("code_eval", test)
        save("code_confirm", train[-256:])


def math():
    old = p.prompts(p.ROOT / "runs/local_judge/math-calibration-v1/questions.jsonl")
    for name in p.ARCHIVES:
        old.update(p.prompts(p.TANGO / name / "train.jsonl"))
    old.update(p.prompts(p.TANGO / p.ARCHIVES[-1] / "eval.jsonl"))
    train = p.pq.read_table(p.TANGO / "datasets/math7500_train.parquet").to_pylist()
    test = p.pq.read_table(p.TEST).to_pylist()
    freq = collections.Counter(
        [p.key(r["extra_info"]["question"]) for r in train]
        + [p.key(r["problem"]) for r in test]
    )

    def collect(rows, tr):
        for i, r in enumerate(rows):
            q, a = (
                (r["extra_info"]["question"], r["extra_info"]["answer"])
                if tr
                else (r["problem"], r["solution"])
            )
            k = p.key(q)
            if k in old or freq[k] > 1 or "[asy]" in q or a.count(r"\boxed{") != 1:
                continue
            m = p.NUMBER.search(a)
            if not m or tr and m[1] != r["reward_model"]["ground_truth"]:
                continue
            if re.search(
                r"\(1\).*\(2\)|round (to|your)|nearest (hundredth|tenth)",
                q,
                re.I | re.S,
            ):
                continue
            yield dict(
                id=str(r["id"]) if tr else f"test{i}",
                prompt=q.strip(),
                label=m[1],
                type=r["type"],
                level=r["level"],
            )

    partition("math", list(collect(train, True)), list(collect(test, False)))


def code(split):
    tok = Tokenizer.from_file(str(p.TOKENIZER))
    train = split == "train"
    src = (
        p.ROOT
        / "data/upstream/cure"
        / ("CodeContests_train.json" if train else "CodeContests.json")
    )
    for i, r in enumerate(json.loads(src.read_bytes())):
        if any(
            not r[k + "_input"]
            or len(r[k + "_input"]) != len(r[k + "_output"])
            or not all(s.strip() for s in r[k + "_input"] + r[k + "_output"])
            for k in ("test", "example")
        ):
            continue
        examples, status = p.clean_examples(r)
        q = p.text(r["question"])
        extra = {p.text(x) for x in r["test_input"]} - {p.text(x) for x, y in examples}
        if (
            status == "uncertain"
            or any(p.text(s) not in q for pair in examples for s in pair)
            or len(extra) < (10 if train else 1)
            or any(len(s) > 5 and s in q for s in extra)
            or p.REVIEW.search(q)
            or len(tok.encode(r["question"]).ids) > 1900
        ):
            continue
        yield dict(
            id=split + str(i),
            prompt=r["question"],
            examples=examples,
            hidden=list(zip(r["test_input"], r["test_output"])),
        )


math()
partition("code", list(code("train")), list(code("test")))
