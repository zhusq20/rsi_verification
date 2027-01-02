import os
import subprocess
import sys
from pathlib import Path

from hidden_data import ARMS, OUT, SEED, order, read
from tokenizers import Tokenizer

data = order()
assert set(q["id"] for q in data).isdisjoint(q["id"] for q in read(OUT / "eval.jsonl"))
tok = Tokenizer.from_file(os.environ["MODEL"] + "/tokenizer.json")
for part in ["train", "eval"]:
    rows = read(OUT / (part + ".jsonl"))
    tests = read(OUT / (part + "-tests.jsonl"))
    assert [q["id"] for q in rows] == [q["id"] for q in tests]
    assert all(
        set(q) == {"id", "prompt"} and len(tok.encode(q["prompt"]).ids) < 1900
        for q in rows
    )
    assert all(len(q["tests"]) == 10 for q in tests)
print("Checked both splits, no test fields in model questions")
jobs = sys.argv[1:] or list(ARMS)
assert len(set(jobs)) == len(jobs) and set(jobs) <= set(ARMS)
for arm in jobs:
    state = Path(os.environ["WORK"]) / f"{OUT.name}-{arm}-{SEED}.pt"
    pidfile = OUT / f"{arm}.pid"
    if pidfile.exists() and Path("/proc", pidfile.read_text().strip()).exists():
        raise RuntimeError(arm + " running")
    assert not (OUT / arm / "complete.json").exists()
    if os.getenv("RESUME") == "1":
        assert state.is_file()
    else:
        assert not (OUT / arm).exists() and not state.exists()
for arm in jobs:
    i = ARMS.index(arm)
    cards = ",".join(str(g) for g in range(i * 4, i * 4 + 4))
    with (OUT / f"{arm}.log").open("a") as f:
        p = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--nproc_per_node=4",
                "--master_addr=127.0.0.1",
                f"--master_port={29842 + i}",
                str(Path(__file__).with_name("train_hidden.py")),
                arm,
            ],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=cards),
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    (OUT / f"{arm}.pid").write_text(str(p.pid))
    print(arm, cards, p.pid)
