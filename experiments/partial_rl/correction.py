"""Exploratory correction on fixed partial programs. No access to the repair split."""

import fcntl
import sys
import numpy as np
from design import OUT, WORK, STEPS, read, save, load
from grade import grade, start
from metrics import MODELS, paired, output


def build(tok):
    from rollout import prompt

    pairs = read(OUT / "candidates.json")
    data = []
    for q in load("audit") + load("test"):
        k = q["id"]
        if k not in pairs:
            continue
        r = pairs[k]["P"]
        j = r["scores"].index("W", 4)
        x, y = q["tests"][j]
        content = (
            q["prompt"]
            + "\n\nAn earlier attempt is shown below. It failed the example that follows. Correct the program so that it solves the full problem.\n\n"
            + r["response"]
            + "\n\nFailing input\n"
            + x
            + "\nExpected output\n"
            + y
            + "\nReturn only the corrected program in one python code block."
        )
        task = dict(id=k, prompt=content, examples=[], shown=j, split=pairs[k]["split"])
        if len(prompt(tok, task)) <= 2048:
            data.append(task)
    return data


def repair(engine, judge, arm):
    from sample import sample

    local = WORK / OUT.name / arm
    local.mkdir(exist_ok=True, parents=True)
    with (local / "correction.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        dest = OUT / arm / "correction.json"
        if dest.exists():
            return
        tasks = build(engine.tok)
        path = OUT / "correction-inputs.json"
        if arm == "base" and not path.exists():
            save(path, tasks)
        assert read(path) == tasks
        results = []
        for i in range(0, len(tasks), 16):
            qs = tasks[i : i + 16]
            seed = 93000000 + 8 * i
            rows = sample(engine, qs, 8, seed)
            assert [(r["id"], r["slot"], r["seed"]) for r in rows] == [
                (q["id"], slot, seed + 8 * j + slot)
                for j, q in enumerate(qs)
                for slot in range(8)
            ]
            grade(judge, rows)
            for r in rows:
                r["length"] = len(r.pop("tokens"))
                assert len(r["scores"]) == 8
            results.extend(rows)
            print("CORRECTION", arm, len(results), flush=True)
        save(dest, results)


def standalone(arm):
    import torch
    from slime_hidden import SlimePolicy
    from weights import load_state

    torch.cuda.set_device(0)
    engine = SlimePolicy(0, 16, nccl_port=30103)
    if arm != "base":
        engine.model.load_state_dict(load_state(arm, STEPS))
        engine.sync()
    judge = start("eval")
    repair(engine, judge, arm)
    judge.stdin.close()
    assert judge.wait(timeout=60) == 0
    engine.engine.shutdown()


def report():
    qs = read(OUT / "correction-inputs.json")
    scores = []
    for m in MODELS:
        rows = read(OUT / m / "correction.json")
        assert [(r["id"], r["slot"]) for r in rows] == [
            (q["id"], slot) for q in qs for slot in range(8)
        ]
        vals = []
        for i, q in enumerate(qs):
            j = q["shown"]

            def metrics(r):
                s = r["scores"]
                return [
                    s[j] == "P",
                    s[:j] + s[j + 1 :] == "P" * 7,
                    s[4:j] + s[j + 1 :] == "PPP",
                    s == "P" * 8,
                ]

            vals.append(np.mean([metrics(r) for r in rows[8 * i : 8 * i + 8]], axis=0))
        scores.append(vals)
    keys = ["shown", "unshown7", "unshown_audit3", "all8"]
    means = []
    diffs = []
    for split in ("train", "test"):
        data = np.array(scores).transpose(1, 0, 2)[[q["split"] == split for q in qs]]
        if not len(data):
            continue
        for m, v in zip(MODELS, data.mean(axis=0)):
            means.append(dict(split=split, model=m, n=len(data), **dict(zip(keys, v))))
        diffs.extend(paired(data, keys, split=split))
    output(OUT / "correction-means.csv", means)
    output(OUT / "correction-contrasts.csv", diffs)


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        standalone(sys.argv[1])
