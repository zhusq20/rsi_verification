"""Rerun paired pass / wrong cases inside the repository's isolation boundary."""

import csv
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from samples import ROOT, HERE, samples, questions, contrasts, extract, sha

PYTHON = "/opt/conda/bin/python"
ISOLATED = ROOT / "experiments/full_rl/isolated.py"


def execute(jail, code, inp):
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            run = subprocess.run(
                [
                    PYTHON,
                    "-I",
                    "-S",
                    "-B",
                    str(jail.parent / "isolated.py"),
                    str(jail),
                    code,
                ],
                input=inp.encode(),
                stdout=out,
                stderr=err,
                timeout=6,
                env={},
                close_fds=True,
            )
        except subprocess.TimeoutExpired:
            return None
        err.seek(0)
        if err.readline(256) != b"READY\n":
            raise RuntimeError("sandbox setup failed")
        if run.returncode:
            return None
        out.seek(0)
        return b" ".join(out.read().split())


def norm(y):
    return b" ".join(y.encode().split())


def prepare(tmp):
    # An independent syscall filter disables networking before the original
    # allowlist is applied. No network namespace allocation is needed.
    src = ISOLATED.read_text()
    check = (
        'if lib.unshare(0x40000000) != 0:\n    raise OSError(c.get_errno(), "netns")'
    )
    assert src.count(check) == 1
    network_filter = """
block=c.c_void_p(sec.seccomp_init(0x7fff0000))
if not block or lib.prctl(38,1,0,0,0):
    raise RuntimeError('sandbox initialization')
for call in b'socket socketpair connect accept accept4 sendto sendmsg sendmmsg recvfrom recvmsg recvmmsg bind listen getsockname getpeername getsockopt setsockopt shutdown'.split():
    number=sec.seccomp_syscall_resolve_name(call)
    if number < 0 or sec.seccomp_rule_add(block,0x00050001,number,0):
        raise RuntimeError('network denial')
if sec.seccomp_load(block):
    raise RuntimeError('network filter')
if lib.socket(2,1,0)!=-1 or c.get_errno()!=1:
    raise RuntimeError('network self-test failed')
"""
    (tmp / "isolated.py").write_text(src.replace(check, network_filter))
    jail = tmp / "jail"
    dest = jail / "opt/conda/lib/python3.10"
    dest.mkdir(parents=True)
    # Replicate experiments/full_rl/prepare.sh without provisioning the training stack.
    subprocess.run(
        [
            "bash",
            "-o",
            "pipefail",
            "-c",
            'tar -C /opt/conda/lib/python3.10 --exclude=site-packages --exclude=__pycache__ --exclude=test -cf - . | tar -C "$1" -xf -',
            "bash",
            str(dest),
        ],
        check=True,
    )
    subprocess.run(["chmod", "-R", "a-w", str(jail)], check=True)
    assert execute(jail, "print(input())", "xyz") == b"xyz"
    assert execute(jail, "import socket; socket.socket()", "") is None
    return jail


def run(tmp):
    qs = questions()
    jobs = {}
    rows = []
    for m, n, i, s, r in samples(qs):
        q = qs[n]
        for key, a, b in contrasts(q, s):
            code = extract(r)
            assert code and s[a] == "P" and s[b] == "W"
            h = sha(code.encode())
            for j in (a, b):
                jobs[n, h, j] = code
            rows.append((m, n, i, key, a, b, h))
    print("records", len(rows), "unique executions", len(jobs), flush=True)

    def task(k):
        n, h, j = k
        return execute(jail, jobs[k], qs[n]["tests"][j][0])

    jail = prepare(tmp)
    outputs = {}
    with ThreadPoolExecutor(int(os.getenv("P0_WORKERS", "16"))) as pool:
        for idx, (k, y) in enumerate(zip(jobs, pool.map(task, jobs)), 1):
            outputs[k] = y
            if idx % 5000 == 0:
                print("checked", idx, flush=True)
    path = HERE / "replay.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "model n slot contrast pass_idx wrong_idx code_sha256 stable same pass01 wrong01 wrong_sha256".split()
        )
        for m, n, i, key, a, b, h in rows:
            x = outputs[n, h, a]
            y = outputs[n, h, b]
            tests = qs[n]["tests"]
            stable = x == norm(tests[a][1]) and y is not None and y != norm(tests[b][1])
            w.writerow(
                [
                    m,
                    n,
                    i,
                    key,
                    a,
                    b,
                    h,
                    int(stable),
                    int(stable and x == y),
                    int(x in (b"0", b"1")),
                    int(y in (b"0", b"1")),
                    sha(y) if y is not None else "",
                ]
            )
    print("done", sha(path.read_bytes()))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))
