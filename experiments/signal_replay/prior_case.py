"""Program-level diagnosis of the one observed ancestral pass on the copied subset.

Neither the modified program nor any new input is used for scoring or training.
"""

from concurrent.futures import ThreadPoolExecutor
from itertools import product
from math import gcd
import os
import tempfile

from batch_judge import private_runner
from diagnostics import SCORES, table
from extended_checks import digest, LABELS
from freeze import SOURCE, OUT
from paid_worker import extract
from selection import read, records, save

MOD = 10**9 + 7
DEST = SCORES / "earlier"


def enumerate_answers(n, k):
    return sum(gcd(*a) for a in product(range(1, k + 1), repeat=n)) % MOD


def independent(n, k):
    # Sum of Euler totients over all divisors of an integer equals the integer.
    phi = list(range(k + 1))
    for p in range(2, k + 1):
        if phi[p] == p:
            for j in range(p, k + 1, p):
                phi[j] -= phi[j] // p
    return sum(phi[j] * pow(k // j, n, MOD) for j in range(1, k + 1)) % MOD


def source(folder, key):
    pair = [
        r
        for i in range(8)
        for r in records(folder / f"part-{i}.jsonl")
        if r["id"] == key
    ]
    assert len(pair) == 1
    return extract(pair[0])


def study():
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    prior = table(DEST / "roster.csv")
    winners = [
        (r["model"], r["id"], r["version"])
        for r in prior
        if r["initial"] == "1"
        and r["model"] in ("initial-0", "matched-100", "matched-200")
        and r["old"] == "1"
    ]
    assert winners == [("matched-200", "test80", "0")]
    early = source(SOURCE / "evaluation/matched-200", "test80-0")
    late = source(OUT / "original/R", "test80-full")
    assert early and late
    for m, v, code in (("matched-200", "0", early), ("R-400", "full", late)):
        assert digest(["test80", code]) == next(
            r["program"]
            for r in prior
            if (r["model"], r["id"], r["version"]) == (m, "test80", v)
        )
    before = "cnt = (K // d) ** N"
    after = "cnt = pow(K // d, N, MOD)"
    assert late.count(before) == 1
    revised = late.replace(before, after)
    q = next(q for q in records(SOURCE / "original.jsonl") if q["id"] == "test80")
    old = q["examples"] + q["hidden"]
    assert len(old) == 13
    old_pairs = {tuple(map(int, x.split())) for x, _ in old}
    invalid = []
    for i, (x, y) in enumerate(old):
        n, k = map(int, x.split())
        if not (2 <= n <= 100000 and 1 <= k <= 100000):
            invalid.append(i)
        assert independent(n, k) == int(y)
    assert invalid == [3, 6]
    small = []
    for n in range(2, 6):
        for k in range(1, 9):
            answer = enumerate_answers(n, k)
            assert answer == independent(n, k)
            if (n, k) not in old_pairs:
                small.append([f"{n} {k}\n", str(answer) + "\n"])
    save(
        DEST / "test80-inputs.json",
        dict(
            added=small,
            original_n=len(old),
            outside_domain_zero_based=invalid,
            substitution=[before, after],
            source_sha=digest(["test80", late]),
        ),
        freeze=True,
    )
    reports = []
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as ex:
        check = private_runner(tmp)
        for m, code in (("ancestor", early), ("uniform", late), ("edited", revised)):
            tests = old + small

            def run_once():
                return "".join(
                    LABELS[r] for r in ex.map(lambda case: check(code, case), tests)
                )

            first = run_once()
            second = run_once()
            reports.append(
                dict(
                    which=m,
                    program=digest(["test80", code]),
                    original=first[: len(old)],
                    small=first[len(old) :],
                    repeat_original=second[: len(old)],
                    repeat_small=second[len(old) :],
                    stable=first == second,
                )
            )
    print(len(small), reports, flush=True)
    report = dict(
        n_small=len(small),
        max_public=old[0],
        outside_domain_zero_based=invalid,
        outcomes=reports,
    )
    save(DEST / "test80.json", report, freeze=True)
    assert read(DEST / "test80.json") == report


if __name__ == "__main__":
    study()
