"""Skip one matched branch only. Measure pass -> wrong and wrong -> pass separately."""

import ast
import csv
import tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import replay
from samples import HERE, questions, samples, extract, sha
from probe import condition, output, literal
from replay import execute, norm


def skip(c, q):
    (x,) = [
        v.test
        for v in ast.walk(ast.parse(c))
        if isinstance(v, ast.If)
        and condition(v.test, q)
        and literal(output(v.body[0])) is not None
    ]
    lines = c.encode().splitlines(keepends=True)
    return (
        b"".join(lines[: x.lineno - 1])
        + lines[x.lineno - 1][: x.col_offset]
        + b"False"
        + lines[x.end_lineno - 1][x.end_col_offset :]
        + b"".join(lines[x.end_lineno :])
    ).decode()


def run(tmp):
    jail = replay.prepare(tmp)
    qs = questions()
    with (HERE / "source.csv").open() as f:
        selected = {
            (int(d["model"]), int(d["n"]), int(d["slot"])): d
            for d in csv.DictReader(f)
            if d["hit_a"] == "1" or d["hit_b"] == "1"
        }
    jobs = {}
    rows = []
    for m, n, i, s, r in samples(qs):
        d = selected.get((m, n, i))
        if d is None:
            continue
        q = qs[n]
        code = extract(r)
        h = sha(code.encode())
        assert h == d["code_sha256"] and s == d["scores"]
        for j, k in [(1, "hit_a"), (q["b"], "hit_b")]:
            if d[k] == "0":
                continue
            jobs[n, h, j] = skip(code, q)
            rows.append((m, n, i, j, s[j], h))

    def task(k):
        n, h, j = k
        x, y = qs[n]["tests"][j]
        o = execute(jail, jobs[k], x)
        return "X" if o is None else ("P" if o == norm(y) else "W")

    with ThreadPoolExecutor(8) as pool:
        res = dict(zip(jobs, pool.map(task, jobs)))
    with (HERE / "ablate.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("model n slot idx before after".split())
        for m, n, i, j, v, h in rows:
            w.writerow([m, n, i, j, v, res[n, h, j]])
    print(len(rows), len(jobs))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))
