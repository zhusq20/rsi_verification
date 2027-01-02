"""Greedy evaluation. Generation and restricted CPU grading are separately resumable."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from evaluate_p0 import tasks as original_tasks, summaries, grade
from freeze import OUT, PREFIX, PLAN, RUNS, original, present
from selection import FIRST, LAST, STOPS, STATUSES, jsonl, read, records, save, sha


def probe_questions():
    """All 800 training prompts. Include the other example, any remaining public cases and the ten audit cases."""
    pool, _ = original()
    raw = RUNS / "qwen3-400/code_formation.jsonl"
    assert (
        sha(raw) == "bd8cade7a0374ee33b4f8abfcb8d1df7d1760dac400ce7ec919faff6a664aa6a"
    )
    tasks = {q["id"]: q for q in records(raw) if q["id"] in pool}
    result = []
    for k, p in pool.items():
        q = tasks[k]
        remaining = [t for t in q["examples"] if t not in p["pair"]]
        assert len(remaining) + 2 == len(q["examples"]) and len(q["hidden"]) == 10
        for j in (0, 1):
            item = present(p, j, j)
            item.update(
                id=f"{k}-{j}", hidden=[p["pair"][1 - j]] + remaining + q["hidden"]
            )
            result.append(item)
    assert len(result) == 800
    return result


def panel_data(panel):
    if panel == "original":
        return original_tasks(), 8
    if panel == "supplement":
        from bd_fresh import fresh

        qs = fresh()
        assert (
            sha(RUNS / "p0-codecontests-bd01/fresh.jsonl")
            == read(PLAN)["supplementary_sha256"]
        )
        return qs, 4
    if panel == "probe":
        return probe_questions(), 16
    raise ValueError(panel)


def identity(arm, panel, qs, parts):
    assert sha(PLAN) == sha(OUT / "plan.json")
    source, step = (PREFIX, FIRST - 1) if arm == "A" else (OUT, LAST)
    meta = sha(source / arm / f"model-{step}.json")
    assert read(source / arm / f"verified-{step}.json") == dict(
        arm=arm, step=step, meta=meta
    )
    if arm == "A":
        assert meta == read(PLAN)["source_meta_sha256"]
    return dict(
        arm=arm,
        step=step,
        panel=panel,
        meta=meta,
        plan_sha=sha(PLAN),
        parts=parts,
        panel_sha=hashlib.sha256(json.dumps(qs, sort_keys=True).encode()).hexdigest(),
    )


def grade_rows(qs, rows, judge):
    request = [{k: r[k] for k in ("id", "stopped", "response")} for r in rows]
    print(json.dumps(request), file=judge.stdin, flush=True)
    tests = json.loads(judge.stdout.readline())
    for q, r, t in zip(qs, rows, tests, strict=True):
        assert q["id"] == r["id"]
        n = len(q["examples"])
        assert n and q["hidden"] and len(t) in (0, n + len(q["hidden"]))
        assert set(t) <= STATUSES and (r["stopped"] or not t)
        r.update(
            public_count=n,
            valid=bool(t),
            tests=t,
            W=bool(t) and all(y == "pass" for y in t[:n]),
            T=bool(t) and all(y == "pass" for y in t),
        )
    return rows


def validate(folder, panel, qs, parts):
    rows = []
    files = {}
    for j in range(parts):
        path = folder / f"part-{j}.jsonl"
        files[path.name] = sha(path)
        for q, r, g in zip(
            qs[j::parts], records(path), records(folder / f"gen-{j}.jsonl"), strict=True
        ):
            assert q["id"] == r["id"]
            assert all(r[k] == x for k, x in g.items()) and r["slot"] == r["seed"] == 0
            tokens = r["tokens"]
            assert 0 < len(tokens) <= 4096 and r["stopped"] == (tokens[-1] in STOPS)
            assert not set(tokens[:-1]).intersection(STOPS)
            assert r["stopped"] or (len(tokens) == 4096 and not r["valid"])
            n = len(q["examples"])
            assert r["public_count"] == n
            t = r["tests"]
            assert set(t) <= STATUSES and len(t) == (
                n + len(q["hidden"]) if r["valid"] else 0
            )
            assert r["W"] == (bool(t) and all(y == "pass" for y in t[:n]))
            assert r["T"] == (bool(t) and all(y == "pass" for y in t))
            rows.append(r)
    assert len(qs) == len({r["id"] for r in rows})
    if panel == "original":
        return summaries(folder)
    return dict(
        n=len(rows),
        files=files,
        strict=sum(r["T"] for r in rows),
        public=sum(r["W"] for r in rows),
        invalid=sum(not r["valid"] for r in rows),
        hidden=sum(
            r["valid"] and all(t == "pass" for t in r["tests"][-10:]) for r in rows
        ),
        cutoff=sum(not r["stopped"] for r in rows),
    )


def evaluate(arm, panel):
    assert (
        os.environ.get("REPLAY_GPU_RUN")
        and os.environ["CUDA_VISIBLE_DEVICES"].isdigit()
    )
    assert Path(os.environ["OUT"]) == OUT
    import torch
    from rollout import Policy
    from weights import restore

    qs, parts = panel_data(panel)
    folder = OUT / panel / arm
    folder.mkdir(exist_ok=True, parents=True)
    ident = identity(arm, panel, qs, parts)
    save(folder / "identity.json", ident, freeze=True)
    assert torch.cuda.device_count() == 1
    torch.cuda.set_device(0)
    policy = Policy(64, 6144, full_prefill=True)
    policy.model.load_state_dict(
        restore(arm, ident["step"], source=PREFIX if arm == "A" else OUT), strict=True
    )
    with subprocess.Popen(
        ["/opt/conda/bin/python", "-B", __file__, "grade", panel],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as judge:
        assert judge.stdout.readline().strip() == "READY"
        for j in range(parts):
            path = folder / f"part-{j}.jsonl"
            if path.exists():
                continue
            part = qs[j::parts]
            gen = folder / f"gen-{j}.jsonl"
            start = time.monotonic()
            if not gen.exists():
                jsonl(gen, policy.generate(part, 1, 0, limit=4096, greedy=True))
            t1 = time.monotonic()
            rows = grade_rows(part, records(gen), judge)
            jsonl(path, rows)
            print(
                arm,
                panel,
                j + 1,
                parts,
                "generation",
                round(t1 - start, 2),
                "grade",
                round(time.monotonic() - t1, 2),
                flush=True,
            )
        judge.stdin.close()
        assert judge.wait(timeout=60) == 0
    save(folder / "summary.json", validate(folder, panel, qs, parts), freeze=True)


if __name__ == "__main__":
    if sys.argv[1] == "grade":
        grade(panel_data(sys.argv[2])[0])
    else:
        evaluate(sys.argv[1], sys.argv[2])
