"""Archive the completed P0 review and compare all arms on paired tasks."""

import csv
from collections import Counter
from itertools import combinations

from behavior import MASKED
from inspect_difference import inspect_difference
from monitor import export
from primary import DEST as PRIMARY, form
from protocol import ARMS, CHECKS, HERE, OUT, SOURCE, read, save, sha
from report import contrast, discordant

DEST = HERE / "four_way"
START = "start-200"
TAGS = [START] + [f"{a}-{s}" for s in CHECKS for a in ARMS]


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def load(name, size):
    rows = table(OUT / name)
    by = {t: [row for row in rows if row["model"] == t] for t in TAGS}
    ids = [r["id"] for r in by[START]]
    assert len(rows) == size * len(TAGS) and len(set(ids)) == len(ids) == size
    assert all([r["id"] for r in group] == ids for group in by.values())
    return by


def main():
    assert sha(OUT / "plan.json") == sha(HERE / "plan.json")
    assert read(OUT / "checked.json")["batches"] == 800
    assert not read(MASKED / "pending.json")
    status = read(OUT / "review-status.json")
    assert not status["pending"] and set(status["counts"]) == set(TAGS)
    assert status["evidence_sha"] == sha(MASKED / "evidence.json")
    evidence = read(MASKED / "evidence.json")
    extra = read(MASKED / "auxiliary.json")
    replay = read(OUT / "replay-all.json")
    assert set(replay) == set(TAGS)
    for tag, review in replay.items():
        counts = review["evaluation_counts"]
        assert counts["programs"] == 368
        assert not any(v for k, v in counts.items() if k.endswith("_change")), tag

    paired, full = load("paired.csv", 77), load("full.csv", 214)
    assert set(evidence) == {
        r["hash"] for rows in paired.values() for r in rows if r["hash"]
    }
    assert extra.keys() <= evidence.keys()
    for rows in paired.values():
        for r in rows:
            assert not int(r["pending"])
            if r["hash"]:
                assert r["state"] == evidence[r["hash"]]["state"]
            r["form"] = form(r, evidence)
    # The auxiliary decisions must leave all released primary observations intact.
    for name, data in [("paired.csv", paired), ("full.csv", full)]:
        assert table(PRIMARY / name) == [
            r for t in (START, "A-400", "E-400") for r in data[t]
        ]
    # discordant() expects the numeric values used by report.py before CSV export.
    for group in paired.values():
        for r in group:
            r["confirmed"] = int(r["confirmed"])
            for k in ("pair_all", "pair_cut", "pair_invalid"):
                r[k] = float(r[k])
    initial = {r["id"] for r in paired[START] if int(r["confirmed"])}
    common = {
        r["id"]
        for i, r in enumerate(paired[START])
        if all(float(paired[f"{a}-400"][i]["pair_invalid"]) == 0 for a in ARMS)
    }
    summary = []
    for tag in TAGS:
        rows = paired[tag]
        states = Counter(r["state"] for r in rows)
        forms = Counter(r["form"] for r in rows)
        yes = {r["id"] for r in rows if int(r["confirmed"])}
        n = states["confirmed"]
        assert (
            n
            == len(yes)
            == sum(forms[k] for k in ("terminal", "branch", "other_fixed"))
        )
        summary.append(
            dict(
                model=tag,
                candidate=sum(int(r["candidate"]) for r in rows),
                confirmed=n,
                excluded=states["excluded"],
                unclear=states["unclear"],
                retained=len(yes & initial),
                new=len(yes - initial),
                common_valid_n=len(common),
                common_valid_confirmed=len(yes & common),
                terminal=forms["terminal"],
                branch=forms["branch"],
                other_fixed=forms["other_fixed"],
                **{
                    k: int(2 * sum(float(r[k]) for r in rows))
                    for k in ("pair_cut", "pair_invalid", "pair_all")
                },
                **{
                    k: sum(int(r[k]) for r in full[tag])
                    for k in ("strict", "hidden", "public", "cutoff", "invalid")
                },
            )
        )
    stats, changes = [], []
    for s in CHECKS:
        for a, b in combinations(ARMS, 2):
            left, right = f"{b}-{s}", f"{a}-{s}"
            for data, fields in [
                (
                    paired,
                    ("confirmed", "candidate", "pair_all", "pair_invalid", "pair_cut"),
                ),
                (full, ("strict", "hidden", "public", "cutoff", "invalid")),
            ]:
                for k in fields:
                    stats.append(contrast(data, left, right, k))
            paired_diff = next(r for r in reversed(stats) if r["metric"] == "confirmed")
            for x, y, k in (
                (left, right, "higher_count"),
                (right, left, "lower_count"),
            ):
                different = discordant(paired, x, y)
                assert len(different) == paired_diff[k]
                changes.extend(different)
    windows = table(OUT / "windows.csv")
    assert len(windows) == 32
    assert [r for r in windows if r["arm"] in "AE"] == table(PRIMARY / "training.csv")
    followup = inspect_difference(changes)
    DEST.mkdir(exist_ok=True)
    export(DEST / "summary.csv", summary)
    export(DEST / "contrasts.csv", stats)
    export(DEST / "discordant.csv", changes)
    export(DEST / "paired.csv", [r for t in TAGS for r in paired[t]])
    export(DEST / "full.csv", [r for t in TAGS for r in full[t]])
    export(DEST / "training.csv", windows)
    save(DEST / "auxiliary.json", extra)
    save(DEST / "d_on_b_only.json", followup)
    save(DEST / "evidence.json", evidence)
    save(DEST / "replay.json", replay)
    inputs = [
        OUT / "plan.json",
        OUT / "shared-201.jsonl",
        MASKED / "decisions.json",
        SOURCE / "evaluation/matched-200/summary.json",
    ]
    for t in TAGS[1:]:
        a, s = t.split("-")
        inputs.extend(
            [OUT / a / f"model-{s}.json", OUT / "evaluation" / t / "summary.json"]
        )
    save(
        DEST / "manifest.json",
        dict(
            inputs={str(f.relative_to(OUT.parent)): sha(f) for f in inputs},
            results={
                p.name: sha(p)
                for p in sorted(DEST.iterdir())
                if p.suffix in (".csv", ".json") and p.name != "manifest.json"
            },
        ),
    )
    print((DEST / "summary.csv").read_text())


if __name__ == "__main__":
    main()
