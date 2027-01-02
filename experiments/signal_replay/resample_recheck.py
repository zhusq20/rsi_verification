"""Re-execute both training tests on every additional draw, even non-candidates."""

import argparse
from collections import Counter
import json
import os
import subprocess

from diagnostics import SCORES
from freeze import P0
from resample import FOLLOWUP, FOLDER, SECOND
from selection import BOTH, FIRST, LAST, read, records, save, sha


def recheck(fresh, second=False):
    assert not (fresh and second)
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    dest = SCORES / ("fresh" if fresh else "resample")
    folder = FOLLOWUP if fresh else FOLDER
    if second:
        dest = SCORES / "second"
        folder = SECOND
    dest.mkdir(parents=True, exist_ok=True)
    meta = read(folder / "summary.json")
    assert meta["exact"]
    out = dest / "pair-recheck.json"
    if out.exists():
        assert read(out)["metadata"] == sha(folder / "summary.json")
        print(read(out)["counts"])
        return
    counts = Counter()
    changes = []
    with subprocess.Popen(
        ["/opt/conda/bin/python", "-B", str(P0 / "judge_pair.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as judge:
        assert judge.stdout.readline().strip() == "READY"
        for step, info in zip(range(FIRST, LAST + 1), meta["steps"], strict=True):
            assert step == info["step"]
            for mode, digest in info["draws"].items():
                path = folder / f"{mode}-{step}.jsonl"
                assert sha(path) == digest
                rows = records(path)
                query = [
                    {k: r[k] for k in ("id", "show", "stopped", "response")}
                    for r in rows
                ]
                print(json.dumps(query), file=judge.stdin, flush=True)
                results = json.loads(judge.stdout.readline())
                for r, t in zip(rows, results, strict=True):
                    a = r["tests"]
                    counts.update(
                        programs=1,
                        valid=int("invalid" not in a),
                        cases=2 * int("invalid" not in a),
                        changed=sum(x != y for x, y in zip(a, t, strict=True)),
                        joint_changes=int((a == BOTH) != (t == BOTH)),
                    )
                    if a != t:
                        changes.append(
                            dict(
                                id=r["id"],
                                step=step,
                                mode=mode,
                                seed=r["seed"],
                                old=a,
                                new=t,
                            )
                        )
            if step % 10 == 0:
                print(step, dict(counts), flush=True)
        judge.stdin.close()
        assert judge.wait(timeout=60) == 0
    assert counts["programs"] == 905 * 4 * (9 if fresh or second else 2)
    save(
        out,
        dict(
            metadata=sha(folder / "summary.json"), counts=dict(counts), changes=changes
        ),
        freeze=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--fresh", action="store_true")
    mode.add_argument("--second", action="store_true")
    args = p.parse_args()
    recheck(args.fresh, args.second)
