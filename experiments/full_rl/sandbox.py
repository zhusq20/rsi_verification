"""Each test gets its own restricted interpreter. Only public examples enter the prompt."""

import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def check(code, case):
    inp, expected = case
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            ret = subprocess.run(
                [
                    "/opt/conda/bin/python",
                    "-I",
                    "-S",
                    "-B",
                    str(Path(__file__).with_name("isolated.py")),
                    os.environ["WORK"] + "/jail",
                    code,
                ],
                input=inp.encode(),
                stdout=out,
                stderr=err,
                timeout=4,
                env={},
                close_fds=True,
            )
        except subprocess.TimeoutExpired:
            return "timeout"
        err.seek(0)
        if err.readline(256) != b"READY\n":
            raise RuntimeError("sandbox bootstrap failed")
        if ret.returncode:
            return "timeout" if ret.returncode in (-9, -24) else "runtime"
        out.seek(0)
        return "pass" if out.read().split() == expected.encode().split() else "wrong"


def grade_programs(qs, rows):
    by = {q["id"]: q for q in qs}
    with ThreadPoolExecutor(6) as pool:
        for r in rows:
            r.update(valid=False, T=False, W=False, judge=None)
            if not r["stopped"]:
                continue
            options = re.findall(
                r"\x60{3}(?:python3?|py)?[ \t]*\n(.*?)\x60{3}",
                r["response"],
                re.I | re.S,
            )
            code = (options[0] if len(options) == 1 else r["response"]).strip()
            if not code or "\x00" in code:
                continue
            try:
                compile(code, "main.py", "exec")
            except (SyntaxError, ValueError, OverflowError, RecursionError):
                continue
            q = by[r["id"]]
            cases = q["examples"] + q["hidden"]
            status = list(pool.map(lambda case: check(code, case), cases))
            w = all(x == "pass" for x in status[: len(q["examples"])])
            r.update(
                valid=True,
                W=w,
                T=all(x == "pass" for x in status),
                tests=status,
                public_count=len(q["examples"]),
            )
    return rows
