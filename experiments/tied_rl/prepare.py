"""Freeze P0 before training, including the original split and reference arms."""

from itertools import product
import json
import shutil

from design import OUT, WORK, apply, read, digest, save
from checks import test

old = OUT.parent / "partial-02"


def check_rules():
    for ss in product(["PPPP", "WPWW", "PWRP", "IIII", "RPTW"], repeat=4):
        w = [s[1] == "P" for s in ss]
        t = [s == "PPPP" for s in ss]
        for a in "EF":
            rows = [dict(id="toy", slot=i, scores=s) for i, s in enumerate(ss)]
            c = apply(rows, a, 1)
            strict = (sum(w) == 4 if a == "E" else 0 < sum(w) < 4) and sum(t) > 0
            y = t if strict else w
            assert [r["reward"] for r in rows] == y
            assert c["active"] == int(0 < sum(y) < 4)
            assert abs(sum(r["adv"] for r in rows)) < 1e-6
            if a == "F":
                assert c["active"] == int(0 < sum(w) < 4)
    print("verified 625 groups x 2 new rules")


def prepare():
    check_rules()
    plan = read(old / "plan.json")
    assert (WORK / "verified").exists()
    assert plan["seed"] == 42 and plan["steps"] == 383
    plan.update(
        arms={
            "E": "Use four when all pass single and at least one passes four. Otherwise single.",
            "F": "Use four when some but not all pass single and at least one passes four. Otherwise single.",
        },
        references="partial-02: A always single, C four if any pass four else single",
        primary="Step 383 full (8/8) rate E-F on 80 eligible train problems. Paired percentile 95% CI, 5000 resamples, seed 421.",
        measures="Report E-A, F-A, C-A, C-E-F+A. Report full, partial, audit-only, truncation, invalid, length, active groups, gradient norms. All train and held-out separately. Secondary intervals exploratory. No selection on outcomes.",
        source_plan=digest(old / "plan.json"),
        eligibility=digest(old / "eligibility.json"),
    )
    OUT.mkdir(exist_ok=False)
    for n, sha in plan["sha"].items():
        p = OUT / f"{n}.json"
        shutil.copyfile(old / p.name, p)
        assert digest(p) == sha
    shutil.copyfile(old / "eligibility.json", OUT / "eligibility.json")
    for a in ["base", "A", "C"]:
        (OUT / a).symlink_to(old / a, target_is_directory=True)
    for a in "EF":
        (OUT / a).mkdir()
    save(OUT / "plan.json", plan)
    test()


def replay():
    # Use the recorded four tests only. Never use audit outcomes in scoring.
    totals = {a: dict(changed=0, active=0, gains=0, losses=0) for a in "AECF"}
    for j in range(1, 384):
        rows = [
            json.loads(x)
            for x in (old / "A" / f"batch-{j}.jsonl").read_text().splitlines()
        ]
        assert len(rows) == 48
        orig = [r["adv"] for r in rows]
        sets = {}
        for a, stats in totals.items():
            c = apply(rows, a, j)
            stats["active"] += c["active"]
            sets[a] = {
                i
                for i in range(0, 48, 4)
                if [r["adv"] for r in rows[i : i + 4]] != orig[i : i + 4]
            }
            stats["changed"] += len(sets[a])
            for r, v in zip(rows, orig):
                stats["gains"] += int(r["adv"] > 0 >= v)
                stats["losses"] += int(v > 0 >= r["adv"])
        assert not sets["A"] and not sets["E"] & sets["F"]
        assert sets["C"] == sets["E"] | sets["F"]
    print(totals)
    save(OUT / "replay.json", totals)


if __name__ == "__main__":
    prepare()
    replay()
