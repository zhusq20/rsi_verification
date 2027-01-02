"""CPU service. The training process receives a status and a binary reward only."""

import json
import re
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

from batch_judge import private_runner
from hidden_data import OUT, read, sha


def extract(r):
    if not r["stopped"]:
        return None
    text = r["response"]
    opts = re.findall(r"`{3}(?:python3?|py)?[ \t]*\n(.*?)`{3}", text, re.I | re.S)
    c = (opts[0] if len(opts) == 1 else text).strip()
    if not c or "\x00" in c:
        return None
    try:
        compile(c, "main.py", "exec")
    except (SyntaxError, ValueError, OverflowError, RecursionError):
        return None
    return c


def cases(split):
    path = OUT / (split + "-tests.jsonl")
    assert (
        sha(path)
        == json.loads((OUT / "settings.json").read_text())["hashes"][path.name]
    )
    return {q["id"]: q for q in read(path)}


def score(check, ts, r):
    c = extract(r)
    if c is None:
        return "invalid"
    for test in ts:
        s = check(c, test)
        if s != "pass":
            return s
    return "pass"


def run(arm):
    assert arm in ("single", "eight")
    tests = {
        k: q["tests"][: 1 if arm == "single" else 8] for k, q in cases("train").items()
    }
    with tempfile.TemporaryDirectory() as root, ThreadPoolExecutor(max_workers=6) as ex:
        check = private_runner(root)
        known = [("1", "1"), ("2", "2")]
        assert [
            score(check, known[:n], dict(stopped=True, response="print(1)"))
            for n in (1, 2)
        ] == ["pass", "wrong"]
        assert (
            score(check, known, dict(stopped=True, response="print(input())")) == "pass"
        )
        assert (
            score(check, known, dict(stopped=False, response="print(input())"))
            == "invalid"
        )
        print("READY", flush=True)
        for line in sys.stdin:
            req = json.loads(line)
            result = list(ex.map(lambda r: score(check, tests[r["id"]], r), req))
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
