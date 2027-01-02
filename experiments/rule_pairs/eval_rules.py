"""After training, evaluate each frozen policy on two single-example versions and the unedited prompt."""

import json
import os
import sys
import time
from design import ARMS, CHECKS, OUT, present, readfile, sha, norm

JOBS = [("initial", 0)] + [(a, s) for s in (400, *CHECKS[:-1]) for a in ARMS]
BASE = OUT / "evaluation"


def tasks():
    settings = json.loads((OUT / "settings.json").read_text())
    for name in ("original.jsonl", "eval.jsonl"):
        assert sha(OUT / name) == settings["files"][name]
    original = readfile(OUT / "original.jsonl")
    by_id = {q["id"]: q for q in original}
    groups = [dict(q, id=q["id"] + "-full") for q in original]
    for p in readfile(OUT / "eval.jsonl"):
        orig = by_id[p["id"]]
        seen = {norm(x) for x, y in orig["examples"]}
        extra = []
        for x, y in orig["hidden"]:
            if norm(x) not in seen:
                extra.append([x, y])
                seen.add(norm(x))
        assert len(extra) >= 10
        for i in (0, 1):
            q = present(p, i, i)
            q.update(id=p["id"] + "-" + str(i), hidden=[p["pair"][1 - i]] + extra)
            groups.append(q)
    assert len(groups) == len({q["id"] for q in groups})
    return groups


def worker(rank):
    import torch
    from rollout import Policy, write
    from sandbox import grade_programs

    qs = tasks()[rank::8]
    policy = Policy(64, 6144, full_prefill=True)
    for arm, step in JOBS:
        dest = BASE / f"{arm}-{step}"
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / f"part-{rank}.jsonl"
        if path.exists():
            assert [q["id"] for q in qs] == [r["id"] for r in readfile(path)]
            continue
        if step:
            state = torch.load(
                OUT / arm / f"model-{step}.pt",
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )
            policy.model.load_state_dict(state, strict=True)
            del state
        rows = policy.generate(qs, 1, 0, limit=4096, greedy=True)
        for attempt in range(3):
            try:
                grade_programs(qs, rows)
                break
            except RuntimeError:
                if attempt == 2:
                    raise
                time.sleep(2)
        write(path, rows)
        print("EVAL", rank, arm, step, time.ctime())


def summary(dest):
    rows = {
        r["id"]: r for rank in range(8) for r in readfile(dest / f"part-{rank}.jsonl")
    }
    assert set(rows) == {q["id"] for q in tasks()}
    full = [r for key, r in rows.items() if key.endswith("-full")]
    paired = readfile(OUT / "eval.jsonl")
    shown = other = 0
    candidates = []
    for q in paired:
        pair = [rows[q["id"] + "-" + str(i)] for i in (0, 1)]
        shown += sum(r["W"] for r in pair)
        other += sum(r["valid"] and r["tests"][1] == "pass" for r in pair)
        if all(
            r["W"]
            and r["tests"][1] != "pass"
            and any(x != "pass" for x in r["tests"][2:])
            for r in pair
        ):
            candidates.append(q["id"])
    stats = dict(
        full_n=len(full),
        strict=sum(r["T"] for r in full),
        public_only=sum(r["W"] and not r["T"] for r in full),
        paired_n=len(paired),
        shown_passes=shown,
        other_passes=other,
        pass_gap=(shown - other) / (2 * len(paired)),
        needs_blind_review=candidates,
    )
    (dest / "summary.json").write_text(json.dumps(stats, indent=2))


def supervise():
    import subprocess
    import fcntl

    BASE.mkdir(exist_ok=True)
    with (BASE / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not all((OUT / arm / "complete.json").exists() for arm in ARMS):
            time.sleep(10)
        # Completion follows the final barrier and the atomic model writes.
        # Let torchrun release the GPUs even if PID 1 leaves zombie entries.
        time.sleep(15)
        procs = [
            subprocess.Popen(
                [sys.executable, __file__, str(rank)],
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank)),
            )
            for rank in range(8)
        ]
        codes = [p.wait() for p in procs]
        if any(codes):
            raise RuntimeError(codes)
        for a, s in JOBS:
            summary(BASE / f"{a}-{s}")
        (BASE / "complete.json").write_text(json.dumps(JOBS))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        supervise()
    else:
        worker(int(sys.argv[1]))
