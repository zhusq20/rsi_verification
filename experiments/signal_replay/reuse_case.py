"""Check an archived, replayed substring program against finite independent oracles."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import itertools
import tempfile

from batch_judge import private_runner
from diagnostics import RESULTS, SCORES, table, write_csv
from extended_checks import digest
from freeze import OUT, load
from paid_worker import extract
from selection import records, read, save, sha

DEST = RESULTS / "uniform-reuse"
QUESTION = "train609"


def brute(text):
    """List disjoint occurrence pairs, and the best pair with touching intervals."""
    n = len(text)
    pairs = [
        (j - i1, k - j)
        for i1 in range(n)
        for j in range(i1 + 1, n + 1)
        for k in range(j, n - (j - i1) + 1)
        if text[i1:j] == text[k : k + j - i1]
    ]
    return max([0] + [v for v, _ in pairs]), max(
        [0] + [v for v, gap in pairs if gap == 0]
    )


def alternative(s):
    """Use Python substring search on the suffix outside an occurrence."""
    choices = [
        s[i:j]
        for i in range(len(s))
        for j in range(i + 1, len(s) + 1)
        if s[i:j] in s[j:]
    ]
    return max(map(len, choices), default=0)


def candidate(arm):
    p = OUT / "probe" / arm
    meta = read(p / "summary.json")
    chosen = []
    for i in range(16):
        f = p / f"part-{i}.jsonl"
        assert sha(f) == meta["files"][f.name]
        chosen.extend(r for r in records(f) if r["id"] == QUESTION + "-0")
    (r,) = chosen
    return r


def examples():
    for n in range(2, 10):
        for terms in itertools.product("ab", repeat=n):
            yield "".join(terms)
    yield from ("xy", "ababa", "abcba", "strangeorange", "aaabaaa", "axbxax")


def check(repeat, workers):
    _, pool, _, bank = load()
    labels = ["history0", "history1", *"ASRT"]
    responses = [bank[QUESTION, v] for v in (0, 1)] + [candidate(m) for m in "ASRT"]
    codes = [extract(r) for r in responses]
    assert all(codes) and pool[QUESTION]["pair"] == [
        ["2\nxy\n", "0\n"],
        ["5\nababa\n", "2\n"],
    ]
    assert responses[0]["step"] == 209 and responses[1]["step"] == 219
    assert codes[0] == codes[4] == codes[5] and codes[3] != codes[0]
    assert [r["T"] for r in responses[2:]] == [True, True, False, False]
    selected = [
        (r["model"], int(r["step"]), int(r["show"]))
        for r in table(SCORES / "replays.csv")
        if r["id"] == QUESTION
    ]
    assert sorted(selected) == [("R", 301, 0), ("R", 388, 1), ("T", 301, 0)]
    unique = defaultdict(list)
    for m, c in zip(labels, codes, strict=True):
        unique[c].append(m)
    strings = list(dict.fromkeys(examples()))
    truth = [brute(s) for s in strings]
    assert all(
        alternative(s) == p and p >= q for s, (p, q) in zip(strings, truth, strict=True)
    )
    assert brute("aba") == (1, 0)
    result = [
        dict(text=s, n=len(s), binary=int(i < 1020), expected=p, touching=t)
        for i, (s, (p, t)) in enumerate(zip(strings, truth, strict=True))
    ]
    assert result[1019]["text"] == "b" * 9 and result[1020]["text"] == "xy"
    counts = 0
    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(workers) as executor:
        judge = private_runner(d)
        for c, names in unique.items():

            def run(r):
                x = f"{r['n']}\n{r['text']}\n"
                real = judge(c, (x, str(r["expected"])))
                if "history0" in names and r["expected"] != r["touching"]:
                    assert (
                        real == "wrong" and judge(c, (x, str(r["touching"]))) == "pass"
                    )
                return real

            outcomes = list(executor.map(run, result))
            for r, z in zip(result, outcomes, strict=True):
                assert z in ("pass", "wrong")
                for m in names:
                    r[m] = int(z == "pass")
            counts += len(outcomes) + int("history0" in names) * sum(
                p != q for p, q in truth
            )
            print(names, outcomes[:1020].count("pass"), flush=True)
    for r in result:
        assert r["history0"] == int(r["expected"] == r["touching"])
    suffix = "-repeat" if repeat else ""
    path = DEST / ("substring" + suffix + ".csv")
    write_csv(path, result, freeze=True)
    if repeat:
        assert sha(path) == sha(DEST / "substring.csv")
    summary = dict(
        programs={m: digest([QUESTION, c]) for m, c in zip(labels, codes, strict=True)},
        tests=len(strings),
        executions=counts,
        selections=selected,
        checks=sha(path),
        by_length={
            n: {m: sum(r[m] for r in result[:1020] if r["n"] == n) for m in labels}
            for n in range(2, 10)
        },
    )
    save(DEST / ("substring" + suffix + ".json"), summary, freeze=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    assert 1 <= args.workers <= 10
    for mode in [False, True]:
        check(mode, args.workers)
