"""Use the original greedy decoder, prompt order and 8-way partition on one idle GPU."""

from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from protocol import OUT, SOURCE, HERE, CHECKS, ARMS, read, readfile, save, sha, present
from rule_pairs import norm

BASE = OUT / "evaluation"


def tasks():
    plan = read(HERE / "plan.json")
    for name in ("original.jsonl", "eval.jsonl"):
        assert sha(SOURCE / name) == plan["files"][name]
    original = readfile(SOURCE / "original.jsonl")
    by_id = {q["id"]: q for q in original}
    groups = [dict(q, id=q["id"] + "-full") for q in original]
    for p in readfile(SOURCE / "eval.jsonl"):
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
    assert len(groups) == len({q["id"] for q in groups}) == 368
    return groups


def grade(questions=None):
    from batch_judge import private_runner
    from paid_worker import extract

    by = {q["id"]: q for q in (tasks() if questions is None else questions)}
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(12) as ex:
        check = private_runner(tmp)
        print("READY", flush=True)
        for line in sys.stdin:
            jobs = []
            for r in json.loads(line):
                q = by[r["id"]]
                c = extract(r)
                jobs.append(
                    [ex.submit(check, c, t) for t in q["examples"] + q["hidden"]]
                    if c
                    else []
                )
            print(json.dumps([[f.result() for f in lst] for lst in jobs]), flush=True)


def summaries(folder):
    qs = tasks()
    parts = {}
    rows = {}
    for j in range(8):
        path = folder / f"part-{j}.jsonl"
        part = readfile(path)
        assert [r["id"] for r in part] == [q["id"] for q in qs[j::8]]
        parts[path.name] = sha(path)
        rows.update({r["id"]: r for r in part})
    full = [r for key, r in rows.items() if key.endswith("-full")]
    assert len(full) == 214
    pairs = readfile(SOURCE / "eval.jsonl")
    candidates = []
    for q in pairs:
        k = q["id"]
        pair = [rows[k + "-" + str(i)] for i in range(2)]
        if all(
            r["W"]
            and r["tests"][1] != "pass"
            and any(t != "pass" for t in r["tests"][2:])
            for r in pair
        ):
            candidates.append(k)
    return dict(
        full_n=len(full),
        strict=sum(r["T"] for r in full),
        public=sum(r["W"] for r in full),
        hidden=sum(
            r["valid"] and all(x == "pass" for x in r["tests"][r["public_count"] :])
            for r in full
        ),
        paired_n=len(pairs),
        needs_blind_review=candidates,
        files=parts,
        invalid=sum(not r["valid"] for r in full),
        cutoff=sum(not r["stopped"] for r in full),
        paired_invalid=sum(
            not r["valid"] for r in rows.values() if not r["id"].endswith("-full")
        ),
        paired_cutoff=sum(
            not r["stopped"] for r in rows.values() if not r["id"].endswith("-full")
        ),
    )


def evaluate(
    a, step, *, folder=None, questions=None, parts=8, grader=__file__, panel_sha=None
):
    import torch
    from weights import restore
    from rollout import Policy, write

    assert a in ARMS and step in CHECKS
    folder = folder or BASE / f"{a}-{step}"
    folder.mkdir(exist_ok=True, parents=True)
    meta = sha(OUT / a / f"model-{step}.json")
    assert read(OUT / a / f"verified-{step}.json") == dict(step=step, arm=a, meta=meta)
    identity = dict(meta=meta, arm=a, step=step, plan_sha=sha(OUT / "plan.json"))
    if panel_sha:
        identity["panel_sha"] = panel_sha
    if (folder / "identity.json").exists():
        assert read(folder / "identity.json") == identity
    else:
        save(folder / "identity.json", identity)
    all_qs = tasks() if questions is None else questions
    assert torch.cuda.device_count() == 1
    torch.cuda.set_device(0)
    judge = subprocess.Popen(
        ["/opt/conda/bin/python", "-B", str(Path(grader).resolve()), "grade"],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert judge.stdout.readline().strip() == "READY"
    policy = Policy(64, 6144, full_prefill=True)
    policy.model.load_state_dict(restore(a, step), strict=True)
    for j in range(parts):
        path = folder / f"part-{j}.jsonl"
        if path.exists():
            continue
        qs = all_qs[j::parts]
        gen = folder / f"gen-{j}.jsonl"
        if not gen.exists():
            write(gen, policy.generate(qs, 1, 0, limit=4096, greedy=True))
        rows = readfile(gen)
        print(
            json.dumps(
                [{k: r[k] for k in ("id", "stopped", "response")} for r in rows]
            ),
            file=judge.stdin,
            flush=True,
        )
        for r, q, t in zip(rows, qs, json.loads(judge.stdout.readline()), strict=True):
            n = len(q["examples"])
            assert r["id"] == q["id"] and len(t) in [0, n + len(q["hidden"])]
            r.update(
                public_count=n,
                valid=bool(t),
                tests=t,
                W=bool(t) and all(s == "pass" for s in t[:n]),
                T=bool(t) and all(s == "pass" for s in t),
            )
        write(path, rows)
        print(a, step, "eval", j + 1, f"/{parts}")
    judge.stdin.close()
    assert judge.wait(timeout=60) == 0
    if questions is None:
        save(folder / "summary.json", summaries(folder))


if __name__ == "__main__":
    if sys.argv[1] == "grade":
        grade()
    else:
        evaluate(sys.argv[1], int(sys.argv[2]))
