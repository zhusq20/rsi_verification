"""Measure sensitivity to time and address-space limits without changing the judge."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import tempfile

from batch_judge import private_runner
from diagnostics import table, write_csv

ERRORS = {
    b"MemoryError": "M",
    b"RecursionError": "D",
    b"ValueError": "V",
    b"OverflowError": "O",
    b"IndexError": "I",
    b"KeyError": "K",
    b"ZeroDivisionError": "Z",
    b"ImportError": "L",
    b"ModuleNotFoundError": "L",
    b"TypeError": "Y",
    b"AssertionError": "A",
}
LIMITS = dict(baseline=(2, 4, 512), larger=(8, 16, 2048))


def diagnostic(folder, budget):
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    private_runner(folder)
    cpu, wall, memory = LIMITS[budget]
    path = Path(folder) / "isolated.py"
    script = path.read_text()
    for src, dst in [
        ("(resource.RLIMIT_CPU, 2)", f"(resource.RLIMIT_CPU, {cpu})"),
        ("(resource.RLIMIT_AS, 512 << 20)", f"(resource.RLIMIT_AS, {memory} << 20)"),
    ]:
        assert script.count(src) == 1
        script = script.replace(src, dst)
    path.write_text(script)
    jail = os.environ["WORK"] + "/jail"

    def check(code, x, y):
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            try:
                ret = subprocess.run(
                    ["/opt/conda/bin/python", "-I", "-S", "-B", str(path), jail, code],
                    input=x.encode(),
                    stdout=out,
                    stderr=err,
                    timeout=wall,
                    env={},
                    close_fds=True,
                )
            except subprocess.TimeoutExpired:
                return "T"
            err.seek(0)
            if err.readline(256) != b"READY\n":
                raise RuntimeError("sandbox bootstrap failed")
            if ret.returncode in (-9, -24):
                return "T"
            if ret.returncode:
                msgs = err.read().splitlines()
                kind = msgs[-1].split(b":", 1)[0] if msgs else b""
                return ERRORS.get(kind, "R")
            out.seek(0)
            return "P" if out.read().split() == y.encode().split() else "W"

    assert check("print(4)", "", "4") == "P"
    assert check("print(4)", "", "5") == "W"
    assert check("import socket; socket.socket()", "", "") not in {"P", "W", "T"}
    assert check("raise MemoryError", "", "0") == "M"
    return check


def run(dest, budget, tests, programs, controls, workers):
    """One new interpreter per input. All programs run on all relevant inputs."""
    with tempfile.TemporaryDirectory() as tmp:
        judge = diagnostic(tmp, budget)
        with ThreadPoolExecutor(workers) as pool:
            for phase, group in [
                ("controls", {k: (k, code) for k, code in controls.items()}),
                ("checks", programs),
                *([("repeat", programs)] if budget == "larger" else []),
            ]:
                path = dest / f"{budget}-{phase}.csv"
                if not path.exists():
                    futures = {}
                    for h, (k, code) in sorted(group.items()):
                        futures[h] = [
                            pool.submit(judge, code, x, y) for _, x, y in tests[k]
                        ]
                    rows = []
                    for h, g in futures.items():
                        status = "".join(t.result() for t in g)
                        if phase == "controls":
                            assert set(status) <= {"P"}, (h, status)
                        rows.append(dict(id=group[h][0], program=h, status=status))
                        if len(rows) % 10 == 0:
                            print(budget, phase, len(rows), len(group), flush=True)
                    write_csv(path, rows, freeze=True)
                ls = table(path)
                assert sorted(group) == [r["program"] for r in ls]
                assert all(len(r["status"]) == len(tests[r["id"]]) for r in ls)
                print(
                    budget,
                    phase,
                    Counter(c for r in ls for c in r["status"]),
                    flush=True,
                )
