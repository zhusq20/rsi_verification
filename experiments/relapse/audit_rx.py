"""Run the archived intervention tests under the project's isolated CPU checker."""

import sys, os, time, tempfile
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from design_rx import OUT, BASE, HERE, ARMS, MODELS, CHECKS
from selection import read, save, sha, records
from io_rx import job, EV, EPLAN, inputs
from grading_rx import jobs

HR = HERE.parent / "history_repair"
sys.path.append(str(HR))
from check_behavior import single
from compare_history import specific
from batch_judge import private_runner
from monitor import code


def old(arm):
    return arm.startswith("base_")


def result(name, tokens=False):
    if old(name):
        arm = name.split("_")[1]
        assert arm in ARMS
        base = BASE / "evaluation" / arm
        info = read(HR / "results/manifest.json")["predictions"][arm]
        assert info["plan"] == read(EPLAN)["base_eval"]
        ids = {q["id"] for q in inputs("p1_SS@5")}
    else:
        base = EV / name
        info = read(base / "summary.json")
        assert info["plan"] == sha(EPLAN) and info["identity"] == sha(
            base / "identity.json"
        )
        assert info["grade"] == sha(HERE / "grading_rx.py")
        ids = None
    file = base / "results.jsonl"
    assert sha(file) == info["digest"]
    data = {}
    for r in records(file):
        if ids is not None and r["id"] not in ids:
            continue
        if not tokens:
            r.pop("tokens")
            r.pop("response")
        k = (r["id"], r["slot"]) if name.startswith("draw_") else r["id"]
        assert k not in data
        data[k] = r
    assert len(data) == (len(ids) if ids else info["n"])
    return data


def event(t):
    return t[:2] == ["pass", "wrong"] and "wrong" in t[2:]


def trace(name):
    mode = "p0" if name.startswith("p0_") else "p1"
    meta = records(OUT / f"{mode}-roster.jsonl")
    by = {q["id"]: q for q in inputs("p0_SS" if mode == "p0" else "p1_SS@5", True)}
    data = result(name, True)
    probes = {}
    futures = {}
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(9) as ex:
        check = private_runner(tmp)
        for q in meta:
            k = q["id"]
            ids = [k + "-0", k + "-1"]
            qs = [by[uid] for uid in ids]
            j = 1 - q["anchor"] if mode == "p0" else 0
            pair = [z["examples"][j] for z in qs]
            extra = qs[0]["hidden"][1:]
            assert qs[1]["hidden"][1:] == extra and all(
                qs[i]["hidden"][0] == pair[1 - i] for i in [0, 1]
            )
            if mode == "p0":
                assert qs[0]["examples"][q["anchor"]] == qs[1]["examples"][q["anchor"]]
            for i, uid in enumerate(ids):
                t = data[uid]["tests"]
                if not t:
                    continue
                hit = (
                    event(t)
                    if mode == "p1"
                    else t[:3] == ["pass", "pass", "wrong"] and "wrong" in t[3:]
                )
                if hit:
                    item = dict(
                        body=qs[0]["prompt"].split("\n\nExample")[0],
                        pair=pair,
                        programs=[code(data[v]) for v in ids],
                        extra=extra,
                    )
                    futures[uid] = (ex.submit(single, check, item, i), pair[i][0])
        for k, (f, x) in futures.items():
            p = f.result()
            p["specific"] = p["kind"] == "branch" and specific(
                p["decision"]["branch"], x
            )
            p["targeted"] = p["specific"] or p["kind"] in ("terminal", "fixed")
            probes[k] = p
    dest = OUT / "traces" / f"{name}.json"
    save(
        dest,
        dict(name=name, script=sha(HERE / "audit_rx.py"), rows=probes),
        freeze=True,
    )
    print(
        name,
        len(probes),
        sum(int(x["targeted"]) for x in probes.values()),
        Counter(p["kind"] for p in probes.values()),
        flush=True,
    )


def serve():
    todo = [f"base_{a}" for a in ARMS] + [
        n for n in jobs() if not n.startswith("draw_")
    ]
    while todo:
        for name in list(todo):
            if (OUT / "traces" / f"{name}.json").exists():
                todo.remove(name)
            elif old(name) or (EV / name / "summary.json").exists():
                trace(name)
                todo.remove(name)
        if todo:
            time.sleep(7)


if __name__ == "__main__":
    serve()
