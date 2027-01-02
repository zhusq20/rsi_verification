"""Check one frozen Codeforces run and its companion split, on CPU."""

import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path
from statistics import mean

from transformers import AutoTokenizer
from pairs import ROOT, ARMS, BATCH, SEEDS, load, schedule, sha
from rollout import prompt


def check_worker():
    # CF 579A. Minimum starting bacteria equals the population count of x.
    req = [
        dict(id="cf-579-A", stopped=True, response=program)
        for program in ("print(bin(int(input())).count('1'))", "print(1)")
    ]
    for mode in (*ARMS, "audit"):
        output = subprocess.check_output(
            [os.environ["JUDGE_PY"], str(Path(__file__).with_name("worker.py")), mode],
            input=json.dumps(req) + "\n",
            text=True,
        )
        ready, values = output.splitlines()
        assert ready == "READY"
        status = json.loads(values)
        if mode == "audit":
            assert status[0] == ["pass"] * 4 and status[1][:2] == ["wrong", "pass"]
        else:
            assert status == ["pass", {"regular": "wrong", "boundary": "pass"}[mode]]


def main():
    train = load("train")
    test = load("eval")
    n = len(train)
    assert n in (60, 400) and len(test) == 100
    other = ROOT.parent / str(460 - n)
    assert sha(ROOT / "eval.json") == sha(other / "eval.json")
    companion = json.loads((other / "train.json").read_text())
    small, big = sorted((train, companion), key=len)
    assert (len(small), len(big)) == (60, 400) and all(q in big for q in small)
    all_rows = big + test
    for field in ("id", "cf_id", "title"):
        assert len({q[field] for q in all_rows}) == 500
    assert (
        len(
            {
                re.sub(r"\d+", "#", "".join(q["prompt"].lower().split()))
                for q in all_rows
            }
        )
        == 500
    )
    tok = AutoTokenizer.from_pretrained(os.environ["MODEL"])
    sizes = []
    for q in all_rows:
        assert len(set(q["indices"])) == len(q["tests"]) == 4
        assert len({tuple(x.split()) for x, y in q["tests"]}) == 4
        assert all(re.fullmatch("-?[0-9]+", y) for x, y in q["tests"])
        a, b = [int(t[0].split()[0]) for t in q["tests"][:2]]
        assert (
            b == q["lower"]
            and b in (0, 1, 2)
            and b + 2 <= a < q["regular_cap_exclusive"] <= 51
        )
        sizes.append(len(prompt(tok, dict(prompt=q["prompt"], examples=[]))))
    assert max(sizes) <= 2048
    for seed in SEEDS:
        order = schedule(seed)
        assert len(order) == 400 * BATCH and order == schedule(seed)
        assert all(
            set(q) == {"id", "prompt", "examples"} and not q["examples"] for q in order
        )
        assert Counter(q["id"] for q in order) == {q["id"]: 4800 // n for q in train}
        for k in (n, BATCH):
            assert all(
                len({q["id"] for q in order[i : i + k]}) == k
                for i in range(0, len(order), k)
            )
    check_worker()
    print(
        "Verified",
        n,
        "training questions, 100 held out, 400 batches for both seeds. Longest prompt",
        max(sizes),
    )
    for rows in [train, test]:
        print(
            "Mean rating",
            mean(r["rating"] for r in rows),
            "0/1 counts",
            [sum(q["tests"][i][1] in ("0", "1") for q in rows) for i in (0, 1)],
        )


if __name__ == "__main__":
    main()
