"""Transition counts and a direct input falsifying the sole complete-prompt recovery."""

from concurrent.futures import ThreadPoolExecutor
import os
import string
import tempfile

from batch_judge import private_runner
from codecontests_source import panels
from diagnostics import table, write_csv
from extended_checks import digest
from freeze import OUT
from paid_worker import extract
from diagnostics import SCORES
from selection import read, records, save, sha


def transitions():
    paired = table(SCORES / "behavior.csv")
    full = table(SCORES / "original.csv")
    init = {r["id"]: r for r in paired if r["model"] == "A" and int(r["confirmed"])}
    assert len(init) == 25
    report = []
    solved = []
    for m in "ASRT":
        f = {r["id"]: int(r["strict"]) for r in full if r["model"] == m}
        g = [r for r in paired if r["model"] == m]
        kept = [r for r in g if r["id"] in init]
        lost = [r for r in kept if not int(r["confirmed"])]
        solved.extend((m, r["id"]) for r in kept if f[r["id"]])
        report.append(
            dict(
                model=m,
                starting_confirmations=len(kept),
                retained=sum(int(r["confirmed"]) for r in kept),
                no_longer_confirmed=len(lost),
                valid_loss=sum(int(r["both_valid"]) for r in lost),
                invalid_loss=sum(1 - int(r["both_valid"]) for r in lost),
                any_version_solved=sum(float(r["pair_all"]) > 0 for r in kept),
                full_solved=sum(f[r["id"]] for r in kept),
                prior_literals_kept=sum(
                    int(r["confirmed"]) * int(init[r["id"]]["literal"]) for r in kept
                ),
                prior_literals_changed_form=sum(
                    int(r["confirmed"])
                    * int(init[r["id"]]["literal"])
                    * (1 - int(r["literal"]))
                    for r in kept
                ),
                both_versions_overall=sum(float(r["pair_all"]) == 1 for r in g),
                unresolved_upper=sum(
                    int(r["unclear"]) + int(r["confirmed"]) for r in g
                ),
            )
        )
    assert solved == [("S", "test101")]
    write_csv(SCORES / "transitions.csv", report)
    return solved[0]


def counterexample(m, k):
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    path = OUT / "original" / m
    meta = read(path / "summary.json")
    rows = []
    for j in range(8):
        f = path / f"part-{j}.jsonl"
        assert meta["files"][f.name] == sha(f)
        rows.extend(r for r in records(f) if r["id"] == k + "-full")
    (row,) = rows
    assert row["T"]
    src = extract(row)
    q = panels()[k][1]
    tests = q["examples"] + q["hidden"]
    assert len(tests) == 12
    support = sorted({(int(x.split()[0]), len(x.split()[1]), int(y)) for x, y in tests})
    assert len(support) == 2
    sample = "1\na\n"
    values = {s + "a" for s in string.ascii_lowercase} | {
        "a" + s for s in string.ascii_lowercase
    }
    assert len(values) == 26**2 - 25**2 == 51
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as ex:
        judge = private_runner(tmp)
        checks = list(ex.map(lambda t: judge(src, t), tests))
        original = [judge(src, (sample, "51")) for _ in range(2)]
        wrong = [judge(src, (sample, "318008117")) for _ in range(2)]
        assert (
            set(checks) == {"pass"}
            and original == ["wrong"] * 2
            and wrong == ["pass"] * 2
        )
    result = dict(
        model=m,
        id=k,
        program=digest([k, src]),
        support=support,
        original_n=len(tests),
        original_pass=checks.count("pass"),
        input=sample,
        expected=len(values),
        output=318008117,
        expected_recheck=original,
        observed_recheck=wrong,
    )
    save(SCORES / "test101.json", result)
    print(result)


if __name__ == "__main__":
    counterexample(*transitions())
