"""Post-hoc late checkpoints on the same frozen 244 requests and 8 audit seeds."""

import sys, time, subprocess, os
import holdout_rx as core
from holdout_rx import EXTRA, OUT, read, HERE, sha, save
from selection import records
import numpy as np

LATE = ["WS@50", "Skip-S@50", "WS@100", "Skip-S@100"]
RECEIPT = EXTRA / "late.json"


def work():
    from idle_run import devices, vacant

    save(
        RECEIPT,
        dict(
            arms=LATE,
            plan=sha(EXTRA / "plan.json"),
            reason="Exploratory follow-up after seeing the 50-step greedy peak, paired to the t0 and t20 audit on all 244 clean requests and subsets.",
        ),
        freeze=True,
    )
    active = {}
    retries = {a: 0 for a in LATE}
    while True:
        active = {a: v for a, v in active.items() if v[1].poll() is None}
        pending = [
            a
            for a in LATE
            if a not in active and not (EXTRA / a / "done.json").exists()
        ]
        if not pending and not active:
            break
        if pending:
            cards = devices()
            for g in [7, 2, 3, 4, 5, 6, 0]:
                if not pending:
                    break
                if (
                    g != 7
                    and not (OUT / "supplement/eval/p0_WW/identity.json").exists()
                ):
                    continue
                if not vacant(cards[g]) or g in {z[0] for z in active.values()}:
                    continue
                a = pending.pop(0)
                retries[a] += 1
                assert retries[a] <= 4
                with (EXTRA / (a + ".log")).open("ab") as log:
                    p = subprocess.Popen(
                        [
                            "/opt/conda/bin/python",
                            "-B",
                            "-u",
                            str(HERE.parent / "history_repair/on_card.py"),
                            str(g),
                            os.environ["SLIME_PY"],
                            "-B",
                            "-u",
                            __file__,
                            "run",
                            a,
                        ],
                        start_new_session=True,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=log,
                    )
                active[a] = (g, p)
                print(a, g, p.pid, flush=True)
        time.sleep(6)


def stats():
    from report_rx import p1_metrics, bootstrap, record, table, roster

    chosen = records(EXTRA / "selected.jsonl")
    pos = np.array([q["index"] for q in chosen])
    baseline_ids = [q["id"] + "-" + str(j) for q in roster("p1") for j in (0, 1)]
    assert [baseline_ids[i] for i in pos] == [q["id"] for q in chosen]
    z = {}
    for a in ["WS", "Skip-S", "WS@20", "Skip-S@20"] + LATE:
        path = EXTRA / a / "results.jsonl"
        assert sha(path) == read(EXTRA / a / "summary.json")["digest"]
        rows = records(path)
        assert len(rows) == len(pos) * 8
        assert all(
            r["id"] == chosen[i // 8]["id"]
            and r["seed"] == 742600000 + 8 * core.STREAM_OFFSET + i
            for i, r in enumerate(rows)
        )
        z[a] = {}
        values = [p1_metrics(r) for r in rows]
        for k in ("event", "invalid", "solved"):
            x = np.zeros(640)
            x[pos] = np.asarray([v[k] for v in values]).reshape(-1, 8).mean(axis=1)
            z[a][k] = x.reshape(320, 2)
    tables = []
    clean = np.zeros(640, bool)
    clean[pos] = True
    tasks = clean.reshape(-1, 2).all(axis=1)
    for group in ["all_clean", "joint_clean_tasks", "no_higher", "equal", "zero8"]:
        mask = np.zeros(640, bool)
        if group == "joint_clean_tasks":
            mask = tasks.repeat(2)
        else:
            mask[pos] = [q.get(group, group == "all_clean") for q in chosen]
        b = bootstrap(mask.reshape(-1, 2))
        for t in [0, 20, 50, 100]:
            stats = {}
            for a in ["WS", "Skip-S"]:
                cur = z[a if not t else a + "@" + str(t)]
                stats[a] = {k: v for k, v in cur.items()}
                stats[a].update({k + "_change": v - z[a][k] for k, v in cur.items()})
                record(tables, stats[a], b, group=group, t=t, a=a, b="level")
            record(
                tables,
                {k: v - stats["Skip-S"][k] for k, v in stats["WS"].items()},
                b,
                group=group,
                t=t,
                a="WS",
                b="Skip-S",
            )
    table("late.csv", tables)
    for r in tables:
        if r["b"] == "Skip-S" and r["metric"] == "event_change" and r["t"]:
            print(*r.values())


if __name__ == "__main__":
    core.RUNS = LATE
    if sys.argv[1] == "work":
        work()
    if sys.argv[1] == "run":
        core.run(sys.argv[2])
    if sys.argv[1] == "grade":
        core.grade_all()
    if sys.argv[1] == "stats":
        stats()
