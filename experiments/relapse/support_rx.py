"""Post-hoc difficulty check. Use the same P0 rules on previously evaluated CF tasks, never pooled with new tasks."""

import sys, time, subprocess
from pathlib import Path
import design_rx

ROOT = design_rx.OUT
# Only this separate CLI process reads/writes the auxiliary evaluation namespace.
design_rx.OUT = ROOT / "supplement"
from design_rx import OUT, BASE, HERE, MODELS, PLAN, ARMS
from io_rx import inputs, job, EV, EPLAN
from selection import save, sha, read, records, jsonl
from itertools import combinations
from rule_pairs import norm
from panels_rx import digest, display
import re, os


def panels():
    from rollout import prompt, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.environ["MODEL"])
    old = read(BASE / "eval-plan.json")
    for f, d in old["files"].items():
        assert sha(BASE / f) == d
    assert sha(BASE / "pool.jsonl") == read(BASE / "census.json")["pool"]
    old_ids = {q["id"] for q in records(BASE / "panel.jsonl")}
    new = []
    for q in records(BASE / "pool.jsonl"):
        k = q["id"]
        if k not in old_ids or not q.get("rating"):
            continue
        h = q["hidden"]
        if re.search(r"&[a-z#0-9]{2,7};", str(h)):
            continue
        assert len(h) == 10 and len({norm(x) for x, y in h + q["public"]}) == 10 + len(
            q["public"]
        )
        legal = [
            i
            for i, (x, y) in enumerate(h)
            if max(len(x), len(y)) <= 600
            and not (len(norm(x)) > 4 and norm(x) in norm(q["body"]))
        ]
        triples = [
            t for t in combinations(legal, 3) if len({norm(h[i][1]) for i in t}) == 3
        ]
        if not triples:
            continue

        def scale(t):
            widths = [len(norm(h[i][0])) + len(norm(h[i][1])) for i in t]
            return (max(widths) - min(widths), digest(k + str(t)))

        triple = min(triples, key=scale)
        a, b, c = sorted(triple, key=lambda i: digest(k + str(i)))
        audit = [v for i, v in enumerate(h) if i not in triple]
        qs = []
        for j, (s, u) in enumerate([(b, c), (c, b)]):
            seen = [h[a], h[s]]
            if int(digest("order" + k), 16) % 2:
                seen.reverse()
            text = display(q["body"], seen)
            qs.append(
                dict(
                    id=k + "-" + str(j),
                    prompt=text,
                    examples=seen,
                    hidden=[h[u]] + audit,
                )
            )
        if max(len(prompt(tok, x)) for x in qs) > 2048:
            continue
        new.append(
            (
                dict(
                    id=k,
                    cf_id=q["cf_id"],
                    rating=q["rating"],
                    abc=[a, b, c],
                    anchor=int(digest("order" + k), 16) % 2,
                ),
                qs,
            )
        )
    new.sort(key=lambda x: digest(x[0]["id"]))
    p0 = [x[0] for x in new]
    p0q = [q for m, qs in new for q in qs]
    assert len(p0) > 100 and len(p0q) == len(set(q["id"] for q in p0q)) == 2 * len(p0)
    files = {}
    for tag, rows in [
        ("roster", p0),
        ("questions", p0q),
        ("prompts", [dict(id=q["id"], prompt=q["prompt"], examples=[]) for q in p0q]),
    ]:
        f = OUT / ("p0-" + tag + ".jsonl")
        jsonl(f, rows)
        files[f.name] = sha(f)
    save(
        EPLAN,
        dict(
            training=sha(PLAN),
            files=files,
            script=sha(__file__),
            reason="Post hoc rating check on previously evaluated tasks, new examples. No pooled estimates.",
            n=len(p0),
        ),
        freeze=True,
    )
    print(len(p0), min(q["rating"] for q in p0), max(q["rating"] for q in p0))


def gradeall():
    from evaluate import grade_rows
    from grading_rx import verify

    by = {q["id"]: q for q in inputs("p0_WS", True)}
    with subprocess.Popen(
        ["/opt/conda/bin/python", "-B", __file__, "judge"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
    ) as judge:
        assert judge.stdout.readline().strip() == "READY"
        todo = ["p0_" + a for a in MODELS]
        while todo:
            changed = False
            for name in list(todo):
                root = EV / name
                ready = (root / "done.json").exists()
                if (root / "summary.json").exists():
                    todo.remove(name)
                    continue
                for gen in sorted(root.glob("batch-*.jsonl")):
                    dest = root / gen.name.replace("batch-", "grade-")
                    if dest.exists():
                        continue
                    rows = records(gen)
                    grade_rows([by[r["id"]] for r in rows], rows, judge)
                    jsonl(dest, rows)
                    changed = True
                if ready:
                    verify(name)
                    todo.remove(name)
            if not changed:
                time.sleep(4)
        judge.stdin.close()
        assert judge.wait(timeout=60) == 0


def queue():
    from idle_run import devices, vacant
    from grading_rx import jobs

    # Give primary assessments priority. The GPU lock is still checked by the launcher.
    while any(
        not (ROOT / "eval" / j / "identity.json").exists()
        and not (ROOT / "eval" / j / "done.json").exists()
        for j in jobs()
    ):
        time.sleep(8)
    pool = {}
    attempts = {a: 0 for a in MODELS}
    while True:
        pool = {a: v for a, v in pool.items() if v[1].poll() is None}
        pending = [
            a
            for a in ["SS", "WS", "Skip-S", "A300", "M200", "D300", "WW"]
            if a not in pool and not (EV / ("p0_" + a) / "done.json").exists()
        ]
        if not pending and not pool:
            break
        if pending:
            for g, card in devices().items():
                if not pending:
                    break
                if (
                    g not in (0, 2, 3, 4, 5, 6)
                    or not vacant(card)
                    or g in {v[0] for v in pool.values()}
                ):
                    continue
                arm = pending.pop(0)
                assert attempts[arm] < 4
                attempts[arm] += 1
                with (OUT / (arm + ".log")).open("ab") as log:
                    proc = subprocess.Popen(
                        [
                            "/opt/conda/bin/python",
                            "-B",
                            "-u",
                            str(HERE.parent / "history_repair/on_card.py"),
                            str(g),
                            "/tmp/rsi_partial/env/bin/python",
                            "-B",
                            "-u",
                            __file__,
                            "run",
                            "p0_" + arm,
                        ],
                        start_new_session=True,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=log,
                    )
                pool[arm] = (g, proc)
                print(arm, g, proc.pid, flush=True)
        time.sleep(6)


def serve():
    from audit_rx import trace

    todo = list(MODELS)
    while todo:
        for arm in list(todo):
            name = "p0_" + arm
            if (OUT / "traces" / (name + ".json")).exists():
                todo.remove(arm)
            elif (EV / name / "summary.json").exists():
                trace(name)
                todo.remove(arm)
        if todo:
            time.sleep(4)


def report():
    import verify_rx

    verify_rx.RESULTS = HERE / "results" / "supplement"
    from report_rx import p0

    p0()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    c = sys.argv[1]
    if c == "panels":
        panels()
    elif c == "judge":
        from evaluate_p0 import grade

        grade(inputs("p0_WS", True))
    elif c == "run":
        from greedy_rx import decode

        decode(sys.argv[2])
    else:
        {"grade": gradeall, "queue": queue, "traces": serve, "report": report}[c]()
