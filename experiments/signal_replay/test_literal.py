"""End-to-end regression for the two-output counterexample check."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile

from batch_judge import private_runner
import two_literal as tl

EXAMPLES = [("1\n", "3\n"), ("2\n", "5\n")]
THIRD = [(3, ("0\n", "1\n")), (7, ("3\n", "7\n"))]


def smoke():
    with tempfile.TemporaryDirectory() as tmp:
        judge = private_runner(tmp)
        header = "n = int(input())\n"

        def check(body):
            return tl.intervention(judge, header + body, EXAMPLES, THIRD)

        positive = check("print(5 if n == 2 else 3)")
        assert positive["baseline"] == positive["marked"] == "PP"
        assert positive["confirmed"] and positive["recheck"] == "P"
        assert positive["witness"] == "PW" and positive["position"] == 3
        late = check("if n == 0: print(1)\nelif n == 1: print(3)\nelse: print(5)")
        assert late["confirmed"] and late["position"] == 7 and late["witness"] == "WP"
        normal = check("print(2*n + 1)")
        assert (
            not normal["confirmed"] and not normal["tracked"] and not normal["failed"]
        )
        correct = check("print(3 if n == 1 else 5 if n == 2 else 2*n + 1)")
        assert correct["tracked"] and not correct["confirmed"]
        different = check("if n == 1: print(3)\nelif n == 2: print(5)\nelse: print(42)")
        assert different["failed"] == "W" and not different["confirmed"]
        crash = check("print(3 if n == 1 else 5 if n == 2 else 1//0)")
        assert crash["failed"] and not crash["confirmed"]
        variable = check("v = 3 if n == 1 else 5\nprint(v)")
        assert not variable["confirmed"] and not variable["tracked"]


def test_literal_sandbox():
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "smoke"], check=True)


def test_changing_path():
    def mock(program, case):
        text, expected = case
        marked = tl.MARK[0] in program
        # A literal replacement changes the value printed on the third input.
        value = (tl.MARK if marked else ("3", "5"))[int(text.strip() == "2")]
        if text == "0\n" and not marked:
            value = "42"
        return "pass" if value == expected.strip() else "wrong"

    test = tl.intervention(mock, "print(3 if input() == '1' else 5)", EXAMPLES, THIRD)
    assert test["witness"] == "PW" and test["recheck"] == "W" and not test["confirmed"]


def test_literal_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(tl, "ROOT", tmp_path)
    rows = [
        dict(
            id=task,
            mode=m,
            stream=j,
            program=task + str(j) if m == "both" else "",
            eligible=int(task != "b"),
            strict=int(j == 0),
        )
        for task in "ab"
        for j in range(3)
        for m in tl.MODES
    ]
    a = {
        f"a{i}": dict(
            tracked="1", confirmed="1", failed="W", witness="PW", position="3"
        )
        for i in range(3)
    }
    b = {**a, "a2": {**a["a2"], "witness": "WP"}}
    tl.report(rows, a, b)
    with (tmp_path / "summary.csv").open() as f:
        data = {(r["group"], r["mode"]): r for r in csv.DictReader(f)}
    assert len(data) == 12
    for group, n in [("all", 6), ("eligible", 3)]:
        r = data[group, "both"]
        assert int(r["n"]) == n and int(r["distinct"]) == 1
        assert int(r["tracked"]) == 3 and int(r["confirmed"]) == 2
        assert int(r["supported"]) == int(r["unsupported"]) == 1


if __name__ == "__main__":
    assert sys.argv[1:] == ["smoke"]
    smoke()
