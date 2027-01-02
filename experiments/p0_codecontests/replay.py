"""Regrade archived programs in the live restricted graders without changing training."""

from collections import Counter
import json
import os
import subprocess
import sys

from evaluate_p0 import tasks
from protocol import ARMS, CHECKS, HERE, SOURCE, OUT, readfile, save, sha


def run(script, batches):
    with subprocess.Popen(
        ["/opt/conda/bin/python", "-B", str(HERE / script), "grade"],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as p:
        assert p.stdout.readline().strip() == "READY"
        for batch in batches:
            print(
                json.dumps(
                    [
                        {
                            k: r[k]
                            for k in ("id", "show", "stopped", "response")
                            if k in r
                        }
                        for r in batch
                    ]
                ),
                file=p.stdin,
                flush=True,
            )
            yield json.loads(p.stdout.readline())
        p.stdin.close()
        assert p.wait(timeout=60) == 0


def regrade(start, *, fresh=False):
    if fresh:
        import bd_fresh

        orig, parts, grader = bd_fresh.fresh(), bd_fresh.PARTS, "bd_fresh.py"
    else:
        orig, parts, grader = tasks(), 8, "evaluate_p0.py"
    batches = [readfile(start / f"part-{j}.jsonl") for j in range(parts)]
    changes = []
    ct = Counter()
    for j, test_batch in enumerate(run(grader, batches)):
        for q, r, t in zip(orig[j::parts], batches[j], test_batch, strict=True):
            assert q["id"] == r["id"]
            n = len(q["examples"])
            assert not t or len(t) == n + len(q["hidden"])
            y = bool(t) and all(s == "pass" for s in t[:n])
            both = bool(t) and all(s == "pass" for s in t)
            old = r.get("tests", [])

            def candidate_side(p):
                return (
                    bool(p)
                    and n == 1
                    and p[0] == "pass"
                    and p[1] != "pass"
                    and any(s != "pass" for s in p[2:])
                )

            ct.update(
                programs=1,
                tests=len(t),
                valid_change=int(bool(t) != r["valid"]),
                shown_change=int(y != r["W"]),
                total_change=int(both != r["T"]),
                hidden_change=int(
                    (bool(t) and all(s == "pass" for s in t[n:]))
                    != (bool(old) and all(s == "pass" for s in old[n:]))
                ),
                candidate_side_change=int(
                    not fresh
                    and not r["id"].endswith("-full")
                    and candidate_side(old) != candidate_side(t)
                ),
            )
            if t != old:
                changes.append(dict(id=r["id"], old=old, new=t))
    assert ct["programs"] == len(orig)
    return dict(evaluation_counts=dict(ct), evaluation_changed=changes)


def main():
    if "--all" in sys.argv:
        paths = {"start-200": SOURCE / "evaluation/matched-200"}
        for s in CHECKS:
            for a in ARMS:
                tag = f"{a}-{s}"
                paths[tag] = OUT / "evaluation" / tag
        data = {}
        for tag, folder in paths.items():
            data[tag] = regrade(folder)
            print(tag, data[tag]["evaluation_counts"], flush=True)
        save(OUT / "replay-all.json", data)
        return
    if "--primary" in sys.argv:
        data = {tag: regrade(OUT / "evaluation" / tag) for tag in ("A-400", "E-400")}
        print(json.dumps(data, indent=2))
        save(OUT / "replay-primary.json", data)
        return
    initial = OUT / "shared-201.jsonl"
    train = readfile(initial)
    (tests,) = run("judge_pair.py", [train])
    assert len(train) == len(tests) == 128
    train_diff = [
        i for i, (t, r) in enumerate(zip(tests, train, strict=True)) if t != r["tests"]
    ]
    info = dict(
        shared_sha=sha(initial),
        training_programs=len(train),
        training_changed=train_diff,
        **regrade(SOURCE / "evaluation/matched-200"),
    )
    print(json.dumps(info, indent=2))
    save(OUT / "replay.json", info)


if __name__ == "__main__":
    main()
