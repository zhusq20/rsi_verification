"""Export the fixed step-400 contrast without depending on the auxiliary jobs."""

from collections import Counter
import csv

from behavior import MASKED
from monitor import check_step, export
from protocol import HERE, OUT, SOURCE, read, readfile, save, sha, training
from report import contrast

DEST = HERE / "results"
TAGS = ["start-200", "A-400", "E-400"]


def form(row, evidence):
    if not int(row["confirmed"]):
        return "unconfirmed"
    info = evidence[row["hash"]]
    assert info["state"] == "confirmed"
    if int(row["literal"]):
        return "terminal"
    branch = "B" in info.get("labels", []) or any(
        "disabled" in side for side in info.get("results", [])
    )
    return "branch" if branch else "other_fixed"


def main():
    assert sha(HERE / "plan.json") == sha(OUT / "plan.json")
    DEST.mkdir(exist_ok=True)
    evidence = read(MASKED / "evidence.json")
    with (OUT / "paired.csv").open() as f:
        paired = [
            dict(r, form=form(r, evidence))
            for r in csv.DictReader(f)
            if r["model"] in TAGS
        ]
    assert len(paired) == 3 * 77 and all(not int(r["pending"]) for r in paired)
    with (OUT / "full.csv").open() as f:
        full = [r for r in csv.DictReader(f) if r["model"] in TAGS]
    assert len(full) == 3 * 214
    items = {r["hash"] for r in paired if r["hash"]}
    for name in ["evidence", "decisions"]:
        data = read(MASKED / (name + ".json"))
        save(
            DEST / (name + ".json"),
            {h: data[h] for h in sorted(items.intersection(data))},
        )
    with (OUT / "contrasts.csv").open() as f:
        stats = [
            r
            for r in csv.DictReader(f)
            if r["left"] == "E-400" and r["right"] == "A-400"
        ]
    by = {tag: [r for r in paired if r["model"] == tag] for tag in TAGS}
    assert len(stats) == 12
    assert (
        float(next(r["diff"] for r in stats if r["metric"] == "confirmed"))
        == contrast(by, "E-400", "A-400", "confirmed")["diff"]
    )
    with (OUT / "discordant.csv").open() as f:
        discordant = [
            r
            for r in csv.DictReader(f)
            if r["confirmed_model"] in TAGS and r["other_model"] in TAGS
        ]
    export(DEST / "discordant.csv", discordant)
    export(DEST / "paired.csv", paired)
    export(DEST / "full.csv", full)
    export(DEST / "contrasts.csv", stats)
    forms = []
    for tag, rows in by.items():
        assert [r["id"] for r in rows] == [r["id"] for r in by["start-200"]]
        z = Counter(r["form"] for r in rows)
        forms.append(
            dict(
                model=tag,
                terminal=z["terminal"],
                branch=z["branch"],
                other_fixed=z["other_fixed"],
                unconfirmed=z["unconfirmed"],
            )
        )
    print(forms)
    export(DEST / "forms.csv", forms)
    print(
        Counter(
            tuple(r["form"] for r in triple)
            for triple in zip(*by.values(), strict=True)
        )
    )
    pool, sched = training()
    first = readfile(OUT / "shared-201.jsonl")
    windows = []
    for arm in "AE":
        for start in range(201, 401, 25):
            c = Counter()
            for step in range(start, start + 25):
                c.update(check_step(arm, step, pool, sched, first))
            windows.append(dict(arm=arm, start=start, end=start + 24, **c))
    export(DEST / "training.csv", windows)
    save(DEST / "replay.json", read(OUT / "replay-primary.json"))
    files = [
        OUT / "plan.json",
        OUT / "shared-201.jsonl",
        SOURCE / "evaluation/matched-200/summary.json",
    ]
    for a in "AE":
        files.extend(
            [
                OUT / a / "model-400.json",
                OUT / "evaluation" / f"{a}-400" / "summary.json",
            ]
        )
    save(
        DEST / "manifest.json",
        dict(
            inputs={str(f.relative_to(OUT.parent)): sha(f) for f in files},
            results={
                f.name: sha(f)
                for f in sorted(DEST.iterdir())
                if f.suffix in (".csv", ".json") and f.name != "manifest.json"
            },
        ),
    )


if __name__ == "__main__":
    main()
