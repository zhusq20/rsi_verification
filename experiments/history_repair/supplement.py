"""Additional private tests for official CF programs passing all initial tests; original dev labels."""

import sys
from collections import Counter
from compare_history import (
    DEST,
    MODELS,
    EV,
    OUT,
    read,
    save,
    sha,
    records,
    output,
    predictions,
    all_tasks,
)
from plan_history import HERE


def checks():
    expanded = read(OUT / "extra.json")
    info = read(OUT / "extra-plan.json")
    assert info["extra"] == sha(OUT / "extra.json")
    results = []
    for arm in MODELS:
        preds = predictions(arm)
        add = read(EV / arm / "extra.json")
        assert set(add) == {
            k + s
            for k, v in expanded.items()
            for s in ["-full", "-0", "-1"]
            if v and preds[k + s]["T"]
        }
        for k, tests in expanded.items():
            for j in ("full", "0", "1"):
                r = preds[k + "-" + j]
                selected = add.get(r["id"], [])
                assert len(selected) == len(tests) * int(r["T"])
                results.append(
                    dict(
                        arm=arm,
                        id=k,
                        prompt=j,
                        n_extra=len(tests),
                        initial=int(r["T"]),
                        checked=len(selected),
                        wrong=int("wrong" in selected),
                        timedout=int("timeout" in selected),
                        runtime=int("runtime" in selected),
                        pass_available=int(r["T"] and not (set(selected) - {"pass"})),
                    )
                )
        for full in (True, False):
            grp = [
                r
                for r in results
                if r["arm"] == arm and (r["prompt"] == "full") == full
            ]
            print(
                arm,
                "full" if full else "paired",
                len(grp),
                "initial",
                sum(r["initial"] for r in grp),
                "rechecked",
                sum(r["checked"] > 0 for r in grp),
                "wrong",
                sum(r["wrong"] for r in grp),
                "timeout",
                sum(r["timedout"] for r in grp),
                "pass available",
                sum(r["pass_available"] for r in grp),
            )
    DEST.mkdir(exist_ok=True)
    output(DEST / "extra.csv", results)
    save(
        DEST / "extra.json",
        dict(
            protocol=info,
            files={m: sha(EV / m / "extra.json") for m in MODELS},
            data=sha(DEST / "extra.csv"),
        ),
    )


def dev():
    items = {}
    mapping = []
    for arm in MODELS:
        data = read(EV / arm / "traces.json")
        raw = read(EV / arm / "masked.json")
        for q in all_tasks():
            if q["panel"] != "dev":
                continue
            k = q["id"]
            row = data[k]
            h = row["key"]
            if all(row["hit"]):
                if "archive" in row:
                    state = row["archive"]
                else:
                    state = "pending"
                    if h not in raw:
                        from behavior import candidate, key

                        rr = predictions(arm)
                        questions = {
                            x["id"]: x for x in records(OUT / "questions.jsonl")
                        }
                        item = candidate(
                            q,
                            [rr[k + "-0"], rr[k + "-1"]],
                            questions[k + "-0"]["hidden"][1:],
                        )
                        assert h == key(item)
                    else:
                        item = raw[h]
                    items[h] = dict(item=item, probes=row["probes"])
            else:
                state = "not_candidate"
            mapping.append(dict(arm=arm, id=k, key=h, state=state))
    save(OUT / "review-dev.json", items, freeze=True)
    print("Unarchived pairs", len(items))
    verdicts = (
        read(HERE / "dev-review.json") if (HERE / "dev-review.json").is_file() else {}
    )
    if not items.keys() == verdicts.keys():
        for h, x in sorted(items.items()):
            print(
                h[:8],
                [
                    (p.get("kind"), p.get("decision", {}).get("branch"))
                    for p in x["probes"]
                ],
            )
        return
    for row in mapping:
        if row["state"] == "pending":
            v = verdicts[row["key"]]
            if v["state"] == "confirmed":
                assert all(
                    p.get("evidence", {}).get("confirmed")
                    for p in items[row["key"]]["probes"]
                )
            assert v["state"] in ("confirmed", "unclear", "excluded")
            row["state"] = v["state"]
    for arm in MODELS:
        print(arm, Counter(r["state"] for r in mapping if r["arm"] == arm))
    DEST.mkdir(exist_ok=True)
    output(DEST / "dev-review.csv", mapping)


if __name__ == "__main__":
    if sys.argv[1] == "dev":
        dev()
    elif sys.argv[1] == "extra":
        checks()
