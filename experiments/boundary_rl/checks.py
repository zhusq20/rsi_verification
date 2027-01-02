"""CPU checks for the frozen data, contrast sign and the isolated reward channel."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from pairs import ARMS, EPOCHS, SEEDS, dataset, load, schedule
from summary import contrast, measures


def check_worker():
    # For train2417, output 1 is correct only for the singleton permutation.
    row = {"id": "train2417", "response": "print(1)", "stopped": True}
    program = str(Path(__file__).with_name("worker.py"))
    for mode in (*ARMS, "audit"):
        out = subprocess.check_output(
            [sys.executable, program, mode], input=json.dumps([row]) + "\n", text=True
        )
        ready, values = out.splitlines()
        assert ready == "READY"
        status = json.loads(values)[0]
        if mode == "audit":
            assert status[:2] == ["wrong", "pass"]
        else:
            assert status == {"regular": "wrong", "boundary": "pass"}[mode]


def main():
    d = dataset()
    assert json.loads(json.dumps(d)) == {s: load(s) for s in d}
    ids = {q["id"] for q in d["train"]}
    assert len(ids) == 60 and len(d["eval"]) == 39
    for seed in SEEDS:
        order = schedule(seed)
        assert len(order) == len(ids) * EPOCHS
        for i in range(0, len(order), len(ids)):
            epoch = order[i : i + len(ids)]
            assert {q["id"] for q in epoch} == ids
            assert all(
                set(q) == {"id", "prompt", "examples"} and not q["examples"]
                for q in epoch
            )
    for q in d["eval"] + d["train"]:
        regular, boundary = q["tests"][:2]
        assert int(regular[0].split()[0]) >= q["lower"] + 2
        assert int(boundary[0].split()[0]) == q["lower"]
    idx = np.array([[0, 1], [1, 0]])
    zero = measures(["invalid", "invalid"])
    both = measures(["pass", "pass", "wrong"])
    x = np.array([measures(["pass", "wrong"]), both])
    y = np.array([measures(["wrong", "pass"]), zero])
    assert contrast(x, y, idx)["mean"] == 1
    assert contrast(y, x, idx)["mean"] == -1
    assert contrast(x, x, idx)["mean"] == 0
    check_worker()
    print("Verified frozen pairs, question isolation, sign, and live scoring.")


if __name__ == "__main__":
    main()
