"""Trace literal answers using the archived intervention protocol. No arbitrary code is run outside private_runner."""

import ast, sys, tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from plan_history import SOURCE, OUT, HERE
from decode_history import EV
from selection import sha, records, read, save
from behavior import key, probe, candidate
from monitor import terminal, code
from batch_judge import private_runner
from tracked_suggest import locations


def all_tasks():
    return [dict(q, panel="dev") for q in records(SOURCE / "eval.jsonl")] + records(
        OUT / "panel.jsonl"
    )


def predictions(arm):
    root = EV / arm
    info = read(root / "summary.json")
    assert info["plan"] == sha(OUT / "eval-plan.json") and info["digest"] == sha(
        root / "results.jsonl"
    )
    return {r["id"]: r for r in records(root / "results.jsonl")}


def single(check, item, i):
    text = item["programs"][i]
    y = item["pair"][i][1].split()
    try:
        if terminal(text) == y:
            z = probe(check, item, i)
            if z["confirmed"]:
                return dict(kind="terminal", evidence=z)
            return dict(kind="unresolved", evidence=z)
        for d in locations(text, y):
            try:
                z = probe(check, item, i, d)
            except (SyntaxError, ValueError, AssertionError, TypeError, RecursionError):
                continue
            if z["confirmed"]:
                return dict(
                    kind="branch" if "branch" in d else "fixed", decision=d, evidence=z
                )
        return dict(kind="unresolved")
    except (SyntaxError, ValueError, AssertionError, TypeError, RecursionError):
        return dict(kind="unresolved")


def run(arm):
    root = EV / arm
    a = predictions(arm)
    qs = {q["id"]: q for q in records(OUT / "questions.jsonl")}
    previous = read(HERE.parent / "signal_replay/results/factorial-42/evidence.json")
    data = {}
    masked = {}
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(10) as ex:
        check = private_runner(tmp)
        futures = {}
        for q in all_tasks():
            k = q["id"]
            pair = [a[f"{k}-{i}"] for i in [0, 1]]
            extra = qs[k + "-0"]["hidden"][1:]
            assert extra == qs[k + "-1"]["hidden"][1:] and len(extra) == 10
            hit = [
                r["W"]
                and r["tests"][1] != "pass"
                and any(t != "pass" for t in r["tests"][2:])
                for r in pair
            ]
            item = dict(
                body=q["body"],
                pair=q["pair"],
                programs=[code(r) for r in pair],
                extra=extra,
            )
            h = key(item)
            data[k] = dict(key=h, hit=hit, probes=[{}, {}])
            if all(hit):
                assert item == candidate(q, pair, extra)
                if q["panel"] == "dev" and h in previous:
                    data[k]["archive"] = previous[h]["state"]
            for i, flag in enumerate(hit):
                if (
                    flag
                    and pair[i]["tests"][1] == "wrong"
                    and "wrong" in pair[i]["tests"][2:]
                ):
                    futures[k, i] = ex.submit(single, check, item, i)
                    masked[h] = item
        for (k, i), f in futures.items():
            data[k]["probes"][i] = f.result()
    save(root / "traces.json", data, freeze=True)
    save(root / "masked.json", masked, freeze=True)
    print(
        arm,
        len(data),
        Counter(p.get("kind") for t in data.values() for p in t["probes"]),
        Counter(t.get("archive") for t in data.values() if all(t["hit"])),
    )


if __name__ == "__main__":
    run(sys.argv[1])
