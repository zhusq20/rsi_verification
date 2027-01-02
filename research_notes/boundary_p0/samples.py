"""Read the locked Codeforces expansion. No inference or grading."""

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "runs/full_rl/boundary-cf-v1/400/expanded"
MODELS = ["base", "42/regular", "42/boundary", "137/regular", "137/boundary"]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def extract(r):
    # Match experiments/hidden_rl/paid_worker.py
    if not r["stopped"]:
        return None
    text = r["response"]
    opts = re.findall(r"```(?:python3?|py)?[ \t]*\n(.*?)```", text, re.I | re.S)
    c = (opts[0] if len(opts) == 1 else text).strip()
    if not c or "\x00" in c:
        return None
    try:
        compile(c, "main.py", "exec")
    except (SyntaxError, ValueError, OverflowError, RecursionError):
        return None
    return c


def secondary(q):
    tests = q["tests"]
    return next(
        (
            j
            for j, (x, y) in enumerate(tests)
            if j >= 2
            and int(x.split()[0]) == q["lower"]
            and y.split() != tests[1][1].split()
        ),
        None,
    )


def questions():
    for line in (DATA / "locked.sha256").read_text().splitlines():
        h, path = line.split(maxsplit=1)
        assert sha((DATA / Path(path).name).read_bytes()) == h
    qs = json.loads((DATA / "items.json").read_bytes())
    assert len(qs) == 918 and len(set(q["id"] for q in qs)) == 918
    for q in qs:
        assert int(q["tests"][1][0].split()[0]) == q["lower"]
        q["b"] = secondary(q)
    assert sum(q["b"] is not None for q in qs) == 240
    return qs


def samples(qs):
    items = sha((DATA / "items.json").read_bytes())

    def read(arg):
        m, k, off, stride = arg
        file = DATA / MODELS[m] / f"sample-{k}-{off}.jsonl"
        blob = file.read_bytes()
        audit = json.loads(file.with_suffix(".audit.json").read_bytes())
        assert audit["source"] == sha(blob) and audit["items"] == items
        rows = [json.loads(line) for line in blob.splitlines()]
        assert len(audit["scores"]) == 8 * len(rows)
        assert set(audit["scores"]) <= set("PWRTI")
        out = []
        for i, r in enumerate(rows):
            n = k + stride * (off + i // 16)
            q = qs[n]
            start = (
                96000000 if not m else int(MODELS[m].split("/")[0]) * 1000000 + 200000
            )
            assert (r["id"], r["slot"], r["seed"]) == (
                q["id"],
                i % 16,
                start + k * 30000 + 16 * off + i,
            )
            out.append((m, n, i % 16, audit["scores"][8 * i : 8 * i + 8], r))
        return out

    args = [
        (m, k, off, stride)
        for m in range(5)
        for stride in [2 if m else 8]
        for k in range(stride)
        for off in range(0, len(qs[k::stride]), 8)
    ]
    seen = set()
    with ThreadPoolExecutor(12) as pool:
        for batch in pool.map(read, args):
            for m, n, i, s, r in batch:
                assert (m, n, i) not in seen
                seen.add((m, n, i))
                yield m, n, i, s, r
    assert len(seen) == 5 * 918 * 16


def contrasts(q, s):
    # Return exactly one wrong case per contrast; a paired case can also be in the audit.
    b = q["b"]
    if b is not None and {s[1], s[b]} == {"P", "W"}:
        yield "pair", (1 if s[1] == "P" else b), (b if s[1] == "P" else 1)
    if "W" in s[4:]:
        for n, k in enumerate(("regular", "minimum")):
            if s[n] == "P":
                yield k, n, s.index("W", 4)
