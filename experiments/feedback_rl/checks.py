"""CPU preflight for a prepared study, independent of the live trainers."""

import json
import os
import subprocess
import tempfile
from pathlib import Path

import torch
from design import ROOT, SEEDS, assignment, questions, sequence
from evaluate import check_batch, jobs
from p1 import basis_and_cap
from report import measures


def checks():
    expected = 8 if (ROOT / "P1_PAUSED.json").exists() else 62
    assert len({folder for _, folder, _ in jobs()}) == expected
    for seed in SEEDS:
        alloc = assignment(seed)
        assert len(set(alloc["switch"])) == 256
        qs = sequence(seed)
        assert set(alloc["switch"]) <= set(q["id"] for q in qs[:512])
        assert set(alloc["paid"].values()) == {0, 1}
        assert set(alloc["paid"]) == set(questions("train")) | set(questions("eval"))
    torch.manual_seed(12)
    u = torch.nn.functional.normalize(torch.randn(64, 256), dim=1)
    v = torch.linalg.svd(u, full_matrices=False)[2]
    for k in (1, 4, 16):
        basis, h = basis_and_cap(u, k, 0.1)
        torch.testing.assert_close(
            basis.T @ basis, v[:k].T @ v[:k], atol=1e-5, rtol=1e-4
        )
        assert h.norm(dim=2).mean(1).max() <= 0.1 + 1e-10
    assert measures("1000000000", 0)["R"] == 1
    assert measures("1000000000", 1)["R"] == -1
    assert measures("1100000000", 0)["shared"] == 1
    assert measures("1100000011", 0)["M"] == 0
    assert measures("1" * 10, 1)["strict"] == 1
    assert measures("I" * 10, 0)["invalid"] == 1
    assert measures("E" * 10, 0)["run_fail"] == 1
    folder = Path(__file__).parent
    worker = subprocess.Popen(
        [os.environ["JUDGE_PY"], str(folder / "replay.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert worker.stdout.readline().strip() == "READY"
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "replay.jsonl"
        rows = [
            dict(id=qs[0]["id"], tokens=[1], stopped=stopped, response="print(123)")
            for stopped in (True, False)
        ]
        check_batch(worker, rows, target)
        masks = [json.loads(line)["mask"] for line in target.read_text().splitlines()]
        assert (
            len(masks[0]) == 10 and set(masks[0]) <= set("01") and masks[1] == "I" * 10
        )
    worker.stdin.close()
    assert worker.wait() == 0
    print(
        "PASS assignments, grid, SVD, cap, R/M, strict, failure masks, isolated replay"
    )


if __name__ == "__main__":
    checks()
