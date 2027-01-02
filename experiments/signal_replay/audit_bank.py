"""Post-selection audit only. Nothing under results/ is an input to the trainer."""

import argparse
import csv
import io
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from collections import Counter

from freeze import HERE, OUT, RUNS, load
from selection import records, save_text, sha
from rule_pairs import norm


def audit(path, workers):
    from batch_judge import private_runner
    from paid_worker import extract

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    plan, pool, _, bank = load()
    raw = RUNS / "qwen3-400/code_formation.jsonl"
    assert (
        sha(raw) == "bd8cade7a0374ee33b4f8abfcb8d1df7d1760dac400ce7ec919faff6a664aa6a"
    )
    data = {q["id"]: q for q in records(raw) if q["id"] in pool}
    assert len(data) == 400
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(workers) as ex:
        check = private_runner(tmp)
        jobs = {}
        for (k, j), r in bank.items():
            q = data[k]
            shown = {norm(x) for x, y in q["examples"]}
            hidden = {norm(x) for x, y in q["hidden"]}
            assert len(hidden) == len(q["hidden"]) == 10 and hidden.isdisjoint(shown)
            assert all(t in q["examples"] for t in pool[k]["pair"])
            code = extract(r)
            assert code
            jobs[k, j] = [
                ex.submit(check, code, t) for t in q["examples"] + q["hidden"]
            ]
        rows = []
        for (k, j), job in jobs.items():
            r = bank[k, j]
            q = data[k]
            results = [x.result() for x in job]
            double = [results[q["examples"].index(t)] for t in pool[k]["pair"]]
            rows.append(
                dict(
                    id=k,
                    show=j,
                    step=r["step"],
                    slot=r["slot"],
                    tokens=len(r["tokens"]),
                    both_recheck=int(double == ["pass"] * 2),
                    public_n=len(results) - 10,
                    public=int(all(t == "pass" for t in results[:-10])),
                    hidden_passed=results[-10:].count("pass"),
                    hidden=int(results[-10:] == ["pass"] * 10),
                    strict=int(all(t == "pass" for t in results)),
                    statuses="".join(
                        {"pass": "P", "wrong": "W", "timeout": "T", "runtime": "R"}[t]
                        for t in results
                    ),
                )
            )
    assert len(rows) == plan["bank_size"]
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    save_text(path, out.getvalue(), freeze=True)
    print(path, sha(path), len(rows))
    print(
        {
            k: sum(r[k] for r in rows)
            for k in ("both_recheck", "public", "hidden", "strict")
        }
    )
    print(Counter(r["hidden_passed"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    audit(
        OUT / "bank-recheck.csv" if args.repeat else HERE / "results/bank.csv",
        args.workers,
    )
