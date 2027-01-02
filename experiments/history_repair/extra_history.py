"""Secondary stress test of apparent passes. Draw up to 30 further non-overlapping official cases per CF task."""

import random, sys, tempfile, re
from concurrent.futures import ThreadPoolExecutor
from plan_history import OUT, HERE
from selection import sha, save, read, records, jsonl
from decode_history import EV
from rule_pairs import norm


def prepare():
    from pool import source_rows
    from collections import Counter

    qs = {q["id"]: q for q in records(OUT / "panel.jsonl") if q["panel"] == "cf"}
    extra = {}
    for k, _, cid, body, public, tests in source_rows():
        if k not in qs:
            continue
        q = qs[k]
        assert q["cf_id"] == cid and q["body"] == body
        taken = {norm(x): norm(y) for x, y in q["public"] + q["hidden"]}
        assert all(
            norm(tests[i][0]) == norm(a) and norm(tests[i][1]) == norm(b)
            for i, (a, b) in zip(q["indices"], q["hidden"], strict=True)
        )
        items = []
        for i, (x, y) in enumerate(tests):
            if not x or not y or max(len(x), len(y)) > 4500:
                continue
            nx, ny = norm(x), norm(y)
            if not nx or not ny or re.search(r"\d\.\d", y):
                continue
            if nx in taken:
                assert taken[nx] == ny
                continue
            taken[nx] = ny
            items.append(
                (
                    i,
                    [
                        x.replace("\r\n", "\n").strip("\n") + "\n",
                        y.replace("\r\n", "\n").strip("\n") + "\n",
                    ],
                )
            )
        extra[k] = random.Random("follow-up/" + k).sample(items, min(len(items), 30))
    assert set(qs) == set(extra)
    print(
        "n, >=1 extra, total tests, >=10 extra, 30 extra",
        len(extra),
        sum(bool(t) for t in extra.values()),
        sum(map(len, extra.values())),
        sum(len(t) >= 10 for t in extra.values()),
        sum(len(t) == 30 for t in extra.values()),
    )
    save(OUT / "extra.json", extra, freeze=True)
    save(
        OUT / "extra-plan.json",
        dict(
            extra=sha(OUT / "extra.json"),
            plan=sha(OUT / "eval-plan.json"),
            script=sha(HERE / "extra_history.py"),
            goal="Secondary only after WS regrade. All CF. Up to 30 further private/official tests for each full and paired program that passed every initial test.",
        ),
        freeze=True,
    )


def evaluate(arm):
    from check_behavior import predictions
    from paid_worker import extract
    from batch_judge import private_runner

    d = read(OUT / "extra-plan.json")
    assert (
        d["extra"] == sha(OUT / "extra.json")
        and d["plan"] == sha(OUT / "eval-plan.json")
        and d["script"] == sha(HERE / "extra_history.py")
    )
    extra = read(OUT / "extra.json")
    rows = predictions(arm)
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(10) as ex:
        check = private_runner(tmp)
        jobs = {}
        for k, ts in extra.items():
            for s in ["-full", "-0", "-1"]:
                r = rows[k + s]
                if r["T"] and ts:
                    text = extract(r)
                    assert text
                    jobs[k + s] = [ex.submit(check, text, test) for i, test in ts]
        out = {k: [f.result() for f in jobs[k]] for k in jobs}
    save(EV / arm / "extra.json", out, freeze=True)
    for group in [True, False]:
        tested = [v for k, v in out.items() if k.endswith("-full") == group]
        print(
            arm,
            "full" if group else "single",
            len(tested),
            sum("wrong" in z for z in tested),
            sum(set(z) != {"pass"} for z in tested),
            sum(map(len, tested)),
        )


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        evaluate(sys.argv[1])
