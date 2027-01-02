"""Extra replication for baseline balance. Only pre-training responses can select the subgroups."""

import sys, os, time, subprocess, fcntl
from design_rx import HERE, OUT, PLAN, identity, CACHE
from io_rx import EPLAN, inputs, weights, STOPS
from selection import save, jsonl, sha, records, read

EXTRA = OUT / "balance"
STREAM_OFFSET = 10000
REPS = 8
RUNS = ["WS", "Skip-S", "WS@20", "Skip-S@20"]


def freeze():
    from report_rx import greedy, shared, result, event

    mat, _ = greedy([0])
    mask = shared(mat)["joint_clean_prompts"].reshape(-1)
    first = {a: result("draw_" + a) for a in ("SS", "WS", "Skip-S")}
    qs = inputs("p1_WS@5")
    selected = []
    for i, q in enumerate(qs):
        if not mask[i]:
            continue
        k = q["id"]
        x = {
            a: [int(event(rows[k, j]["tests"])) for j in range(8)]
            for a, rows in first.items()
        }
        c = {a: sum(t[:4]) for a, t in x.items()}
        selected.append(
            dict(
                id=k,
                index=i,
                screen=c,
                no_higher=c["WS"] <= c["Skip-S"],
                lower=c["WS"] < c["Skip-S"],
                equal=len(set(c.values())) == 1,
                zero8=not any(sum(t) for t in x.values()),
            )
        )
    assert (
        len(selected) == 244
        and sum(s["no_higher"] for s in selected) == 195
        and sum(s["zero8"] for s in selected) == 119
    )
    jsonl(EXTRA / "selected.jsonl", selected)
    save(
        EXTRA / "plan.json",
        dict(
            evaluation=sha(EPLAN),
            script=sha(__file__),
            selection=sha(EXTRA / "selected.jsonl"),
            draw=sha(HERE / "draw_rx.py"),
            runs=RUNS,
            draws=REPS,
            offset=STREAM_OFFSET,
            reason="Post hoc after observing original baseline holdout imbalance, before analysis of follow-up. New paired seeds for all 244 common clean prompts.",
            subgroup="WS no higher than Skip-S on four screening samples, all arms greedy valid and no event. Check fresh t0 and change to t20. Additional check on all eight screen samples zero in all arms. No threshold search.",
        ),
        freeze=True,
    )
    print("Frozen balance check", len(selected), flush=True)


def data(answers):
    p = read(EXTRA / "plan.json")
    assert (
        sha(__file__) == p["script"]
        and p["evaluation"] == sha(EPLAN)
        and p["draw"] == sha(HERE / "draw_rx.py")
    )
    assert sha(EXTRA / "selected.jsonl") == p["selection"]
    panel = inputs("p1_WS@5", answers)
    return [panel[s["index"]] for s in records(EXTRA / "selected.jsonl")]


def run(arm):
    import torch, torch.distributed as dist
    from draw_rx import draw
    from slime_hidden import SlimePolicy

    assert (
        arm in RUNS
        and os.environ.get("REPLAY_GPU_RUN")
        and torch.cuda.device_count() == 1
    )
    root = EXTRA / arm
    root.mkdir(exist_ok=True)
    qs = data(False)
    torch.cuda.set_device(0)
    torch.manual_seed(42)
    dist.init_process_group(
        "nccl", init_method=f"file://{CACHE}/paired-{os.getpid()}", rank=0, world_size=1
    )
    policy = SlimePolicy(
        0, 32, nccl_port=31050 + int(os.environ["CUDA_VISIBLE_DEVICES"]), seed=42
    )
    save(
        root / "identity.json",
        dict(plan=sha(EXTRA / "plan.json"), source=identity(arm)),
        freeze=True,
    )
    files = {}
    try:
        policy.model.load_state_dict(weights(arm), strict=True)
        policy.sync()
        for i in range(0, len(qs), 16):
            f = root / f"batch-{i:04d}.jsonl"
            if not f.exists():
                out = policy.engine.loop.run_until_complete(
                    draw(policy, qs[i : i + 16], STREAM_OFFSET + i, range(REPS))
                )
                jsonl(f, out)
            files[f.name] = sha(f)
            print("independent", arm, i, len(qs), flush=True)
        save(root / "done.json", files, freeze=True)
    finally:
        policy.engine.shutdown()
        dist.destroy_process_group()


def grade_all():
    from evaluate import grade_rows

    qs = data(True)
    by = {q["id"]: q for q in qs}
    with subprocess.Popen(
        ["/opt/conda/bin/python", "-B", __file__, "judge"],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as judge:
        assert judge.stdout.readline().strip() == "READY"
        for arm in RUNS:
            d = EXTRA / arm
            while True:
                ready = (d / "done.json").exists()
                for f in sorted(d.glob("batch-*.jsonl")):
                    dest = d / f.name.replace("batch-", "grade-")
                    if dest.exists():
                        continue
                    z = records(f)
                    grade_rows([by[r["id"]] for r in z], z, judge)
                    jsonl(dest, z)
                if ready:
                    break
                time.sleep(5)
            rows = []
            for fn, h in read(d / "done.json").items():
                assert sha(d / fn) == h
                for g, r in zip(
                    records(d / fn),
                    records(d / fn.replace("batch-", "grade-")),
                    strict=True,
                ):
                    assert all(r[k] == v for k, v in g.items())
                    rows.append(r)
            assert len(rows) == len(qs) * 8
            for i, r in enumerate(rows):
                assert r["id"] == qs[i // 8]["id"] and r["slot"] == i % 8
                assert (
                    r["seed"] == 742600000 + 8 * STREAM_OFFSET + i
                    and 0 < len(r["tokens"]) <= 2048
                )
                assert r["stopped"] == (r["tokens"][-1] in STOPS) and (
                    r["stopped"] or len(r["tokens"]) == 2048
                )
                assert len(r["tests"]) in [0, 12]
            jsonl(d / "results.jsonl", rows)
            save(
                d / "summary.json",
                dict(
                    digest=sha(d / "results.jsonl"),
                    n=len(rows),
                    plan=sha(EXTRA / "plan.json"),
                ),
                freeze=True,
            )
            print(arm, len(rows), flush=True)
        judge.stdin.close()
        assert judge.wait(timeout=60) == 0


def queue():
    from idle_run import devices, vacant

    for arm in RUNS:
        for retry in range(4):
            if (EXTRA / arm / "done.json").exists():
                break
            while True:
                cards = devices()
                free = [
                    i
                    for i in (7, 0, 2, 3, 4, 5, 6)
                    if vacant(cards[i])
                    and (
                        i == 7
                        or (OUT / "queue.log").read_text().endswith("ALL DECODED\n")
                    )
                ]
                if free:
                    break
                time.sleep(8)
            with (EXTRA / (arm + ".log")).open("ab") as log:
                print(arm, free[0], flush=True)
                subprocess.run(
                    [
                        "/opt/conda/bin/python",
                        "-B",
                        "-u",
                        str(HERE.parent / "history_repair/on_card.py"),
                        str(free[0]),
                        os.environ["SLIME_PY"],
                        "-B",
                        "-u",
                        __file__,
                        "run",
                        arm,
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                )
        assert (EXTRA / arm / "done.json").exists()


if __name__ == "__main__":
    EXTRA.mkdir(exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "run":
        run(sys.argv[2])
    elif cmd == "judge":
        from evaluate_p0 import grade

        grade(data(True))
    else:
        {"freeze": freeze, "grade": grade_all, "queue": queue}[cmd]()
