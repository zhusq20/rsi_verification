"""An additional frozen ability panel drawn outside training and paper 2."""

import json
import os
import random
import re
import sys

from evaluate_p0 import evaluate, grade
from protocol import HERE, OUT, SEED, SOURCE, read, readfile, save, sha
from rule_pairs import norm

QUEUE = OUT.parent / "p0-codecontests-bd01"
PLAN = HERE / "bd_replications/fresh.json"
DATA = QUEUE / "fresh.jsonl"
N, PARTS = 256, 4
POOL_SHA = "bd8cade7a0374ee33b4f8abfcb8d1df7d1760dac400ce7ec919faff6a664aa6a"


def family(prompt):
    body = re.split(r"(?im)^Examples?[ \t]*:?[ \t]*$", prompt)[0]
    return re.sub(r"\d+", "#", re.sub(r"\s+", "", body.lower()))


def freeze():
    from tokenizers import Tokenizer

    pool = OUT.parent / "qwen3-400/code_formation.jsonl"
    assert sha(pool) == POOL_SHA
    tok = Tokenizer.from_file(os.path.join(os.environ["MODEL"], "tokenizer.json"))
    used = [
        q
        for f in ("train", "pilot", "original")
        for q in readfile(SOURCE / f"{f}.jsonl")
    ]
    seen = {family(q.get("body") or q["prompt"]) for q in used}
    ids = {q["id"] for q in used}
    full = readfile(pool)
    assert len(full) == 1536 and len(ids.intersection(q["id"] for q in full)) == 400
    eligible = []
    for q in full:
        sig = family(q["prompt"])
        if q["id"] in ids or sig in seen:
            continue
        cases = q["examples"] + q["hidden"]
        inputs = [norm(x) for x, y in cases]
        if (
            not q["examples"]
            or len(q["hidden"]) != 10
            or len(set(inputs)) != len(inputs)
        ):
            continue
        if any(
            len(norm(x)) > 5 and norm(x) in norm(q["prompt"]) for x, y in q["hidden"]
        ):
            continue
        if len(tok.encode(q["prompt"]).ids) > 1900:
            continue
        eligible.append(q)
        seen.add(sig)
    selected = random.Random(20261229).sample(eligible, N)
    content = "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in selected)
    if DATA.exists():
        assert DATA.read_text() == content
    else:
        DATA.write_text(content)
    config = dict(
        source="qwen3-400/code_formation.jsonl",
        source_sha=POOL_SHA,
        excluded="400 actual training IDs plus task families from training, pilot and original evaluation; no paper-2 data.",
        eligible=len(eligible),
        selection_seed=20261229,
        ids=[q["id"] for q in selected],
        panel_sha=sha(DATA),
        seeds=[42, 142, 242],
        arms="BD",
        step=400,
        evaluation="Additional evaluation, separate from original 214. Same complete greedy prompts, up to 4096 output tokens. 10 distinct extra inputs per task disjoint from public examples. Invalid counts as failed.",
        outcomes="All available tests, hidden only, public only, truncation, invalid. Paired task bootstrap across same 256 tasks for every seed.",
    )
    if PLAN.exists():
        assert read(PLAN) == config
    else:
        save(PLAN, config)
    print(len(eligible), len(selected), config["panel_sha"])


def fresh():
    assert sha(DATA) == read(PLAN)["panel_sha"]
    qs = readfile(DATA)
    assert len(qs) == N and [q["id"] for q in qs] == read(PLAN)["ids"]
    return qs


def results(folder):
    qs = fresh()
    by = {}
    files = {}
    for j in range(PARTS):
        f = folder / f"part-{j}.jsonl"
        files[f.name] = sha(f)
        for q, r in zip(qs[j::PARTS], readfile(f), strict=True):
            assert q["id"] == r["id"] and r["public_count"] == len(q["examples"])
            assert len(r["tests"]) == (len(q["examples"]) + 10 if r["valid"] else 0)
            by[q["id"]] = r
    assert len(by) == N
    return [
        dict(
            id=q["id"],
            strict=int(r["T"]),
            public=int(r["W"]),
            hidden=int(r["valid"] and all(t == "pass" for t in r["tests"][-10:])),
            invalid=int(not r["valid"]),
            cutoff=int(not r["stopped"]),
            length=len(r["tokens"]),
        )
        for q in qs
        for r in [by[q["id"]]]
    ], files


def main(arm, step):
    assert step == 400 and SEED in (42, 142, 242) and arm in "BD"
    folder = QUEUE / "fresh" / f"{SEED}-{arm}"
    evaluate(
        arm,
        step,
        folder=folder,
        questions=fresh(),
        parts=PARTS,
        grader=__file__,
        panel_sha=sha(DATA),
    )
    rows, files = results(folder)
    save(
        folder / "summary.json",
        dict(
            n=N,
            files=files,
            **{
                k: sum(r[k] for r in rows)
                for k in ("strict", "hidden", "public", "cutoff", "invalid")
            },
        ),
    )


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze()
    elif sys.argv[1] == "grade":
        grade(fresh())
    else:
        main(sys.argv[1], int(sys.argv[2]))
