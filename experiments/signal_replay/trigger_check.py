"""Retrospective checks for archive test stability and alternative zero-reward triggers."""

from collections import Counter
import math

from archive_audit import TRACKS, DEST, PREFIX, RUNS, legacy
from diagnostics import grade_weights, table, write_csv
from freeze import original, source_rows, verify
from selection import BOTH, FIRST, LAST, groups, read, records, save, sha


def stability():
    paths = [DEST / f"checks{suffix}.csv" for suffix in ("", "-repeat")]
    a, b = [{r["program"]: r for r in table(path)} for path in paths]
    assert set(a) == set(b)
    changed = []
    tests = 0
    for tag, r in a.items():
        t = b[tag]
        assert r["id"] == t["id"]
        tests += len(r["statuses"])
        for j, (x, y) in enumerate(zip(r["statuses"], t["statuses"], strict=True)):
            if x != y:
                changed.append(
                    dict(id=r["id"], program=tag, index=j, initial=x, repeat=y)
                )
    manifest = dict(
        programs=len(a),
        tests=tests,
        sha256={p.name: sha(p) for p in paths},
        pass_changes=sum(
            (c["initial"] == "P") != (c["repeat"] == "P") for c in changed
        ),
        changes=changed,
        program_label_changes={
            m: sum(r[m] != b[h][m] for h, r in a.items())
            for m in ("strict", "hidden", "public", "recheck")
        },
    )
    save(DEST / "replication.json", manifest)
    print("Archive test reruns", manifest)
    return a


def trajectory(base, pool, arm, seed, bank):
    folder = PREFIX if seed == 42 else RUNS / f"p0-codecontests-bd01-s{seed}"
    schedule = base if seed == 42 else records(folder / "schedule.jsonl")
    if seed != 42:
        assert (
            sha(folder / "schedule.jsonl")
            == read(folder / "plan.json")["continuation_schedule_sha256"]
        )
    verify(schedule, list(pool))
    rules = ("all_shown", "any_zero_group", "other_zero_groups")
    totals = {r: Counter() for r in rules}
    for s in range(FIRST, LAST + 1):
        data = (
            legacy(schedule, arm, s)
            if arm in ("matched", "independent")
            else source_rows(schedule, s, arm, folder, seed)
        )
        targets = {r: set() for r in rules}
        for k, g in groups(data):
            if any(r["tests"] == BOTH for r in g):
                continue
            rule = (
                "all_shown"
                if all(r["tests"][0] == "pass" for r in g)
                else "other_zero_groups"
            )
            for pattern in (rule, "any_zero_group"):
                totals[pattern]["events"] += 1
                targets[pattern].add(k)
        for rule, prompts in targets.items():
            block = prompts.intersection(bank)
            expected = grade_weights(bank, block)
            totals[rule].update(
                covered=len(block),
                covered_good=sum(bank[k] for k in block),
                targeted=min(len(block), 2),
                expected_pass=sum(p * bank[k] for k, p in expected.items()),
            )
    for m in ("events", "covered", "covered_good"):
        assert (
            totals["all_shown"][m] + totals["other_zero_groups"][m]
            == totals["any_zero_group"][m]
        )
    result = []
    for rule, row in totals.items():
        uniform = sum(bank.values()) / len(bank)
        expected = row["expected_pass"] / 200
        result.append(
            dict(
                trajectory=f"{arm}-{seed}",
                trigger=rule,
                **row,
                uniform_pass_pct=100 * uniform,
                priority_pass_pct=100 * expected,
                diff_pp=100 * (expected - uniform),
            )
        )
    return result


def main():
    checks = stability()
    candidates = table(DEST / "candidates.csv")
    main = {r["trajectory"]: r for r in table(DEST / "trajectories.csv")}
    pool, base = original()
    output = []
    for arm, seed in TRACKS:
        name = f"{arm}-{seed}"
        bank = {
            (r["id"], int(r["show"])): int(checks[r["program"]]["strict"])
            for r in candidates
            if r["trajectory"] == name and int(r["first"])
        }
        a = main[name]
        assert len(bank) == int(a["bank"])
        rows = trajectory(base, pool, arm, seed, bank)
        for k, m in (
            ("events", "stalled"),
            ("covered", "covered"),
            ("covered_good", "strict_covered"),
            ("targeted", "capped"),
        ):
            assert rows[0][k] == int(a[m])
        assert math.isclose(
            rows[0]["diff_pp"], float(a["strict_diff_pp"]), abs_tol=1e-8
        )
        print(
            name,
            [
                (r["events"], r["covered"], r["targeted"], round(r["diff_pp"], 2))
                for r in rows
            ],
            flush=True,
        )
        output.extend(rows)
    write_csv(DEST / "triggers.csv", output)


if __name__ == "__main__":
    main()
