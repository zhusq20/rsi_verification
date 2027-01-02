"""Re-score replay's source recurrence under exact token and parsed Python matches."""

import ast
from collections import Counter
from collections import defaultdict

from diagnostics import RESULTS, table, write_csv
from exposure_time import describe, DEST as TIME, LOG
from extended_checks import digest
from freeze import HERE, OUT, load
from paid_worker import extract
from reuse_case import DEST
from selection import key, read, save, records, sha
from train_small_audit import screen
from uniform_exposure import exposure, pair_summary, DEST as PROBE

DESIGN = HERE / "protocol/REUSE_AUDIT_zh.md"
LABELS = ("source", "tokens", "syntax")
ARCH = RESULTS / "full-bank"


def identity(r):
    text = extract(r)
    if not text:
        return None
    return (
        digest([text]),
        digest(r["tokens"]),
        digest(ast.dump(ast.parse(text), include_attributes=False)),
    )


def compare(old, r):
    sig = identity(r)
    if sig is None:
        return [0] * 3
    vals = [int(a == b) for a, b in zip(old, sig, strict=True)]
    assert vals[1] <= vals[0] <= vals[2]
    return vals


def prompt(row):
    return row["id"], int(row["show"])


def probe_signatures(bank):
    out = []
    known = {prompt(q): q for q in table(PROBE / "prompts.csv")}
    for m in "ASR":
        p = OUT / "probe" / m
        meta = read(p / "summary.json")
        for i in range(16):
            f = p / f"part-{i}.jsonl"
            assert sha(f) == meta["files"][f.name]
            for row in records(f):
                k, v = row["id"].rsplit("-", 1)
                q = k, int(v)
                if q not in bank:
                    continue
                labels = compare(bank[q], row)
                assert labels[0] == int(known[q][m + "_same_code"])
                out.append(
                    dict(
                        model=m,
                        id=k,
                        show=int(v),
                        **dict(zip(LABELS, labels, strict=True)),
                    )
                )
    assert len(out) == 1260
    return out


def training_signatures(bank):
    known = {(int(r["step"]), prompt(r)): r for r in table(TIME / "visits.csv")}
    out = []
    for arm, study in [("R", "RT"), ("S", "AS")]:
        hashes = read(LOG / study / "selection.json")["batches"][arm]
        for step in range(301, 401):
            p = OUT / arm / f"batch-{step}.jsonl"
            assert sha(p) == hashes[step - 301]
            by = defaultdict(Counter)
            for r in records(p):
                q = key(r)
                if q not in bank:
                    continue
                counts = compare(bank[q], r)
                by[q].update(dict(zip(LABELS, counts, strict=True)))
            for (k, v), c in by.items():
                assert int(known[step, (k, v)][arm + "_same_code"]) == c["source"]
                out.append(dict(model=arm, step=step, id=k, show=v, **dict(c)))
    assert len(out) == 3360
    return out


def report(probes, times):
    scores = []
    pairs = []
    periods = []
    greedy = {(r["model"], prompt(r)): r for r in probes}
    training = {(r["model"], r["step"], prompt(r)): r for r in times}
    for name in LABELS:
        rows = table(PROBE / "prompts.csv")
        for r in rows:
            for k in list(r):
                if k not in ("id", "archive", "steps"):
                    r[k] = int(r[k])
            for m in "ASR":
                r[m + "_same_code"] = greedy[m, prompt(r)][name]
                r[m + "_old_good"] = r["verified"] * r[m + "_same_code"]
                r[m + "_old_bad"] = (1 - r["verified"]) * r[m + "_same_code"]
        for r in exposure(rows, "all"):
            if r["contrast"] == "R-S" and r["metric"] in (
                "same_code",
                "old_good",
                "old_bad",
            ):
                print(
                    name,
                    r["metric"],
                    *(round(r[k], 2) for k in ("diff", "lo", "hi")),
                    flush=True,
                )
                scores.append(dict(match=name, **r))
        for d in (False, True):
            comp, _ = pair_summary(rows, d)
            for r in comp:
                if r["contrast"] == "R-S" and r["metric"] in (
                    "same_code",
                    "old_good",
                    "old_bad",
                ):
                    pairs.append(dict(match=name, **r))
        visits = table(TIME / "visits.csv")
        for r in visits:
            for k in r:
                if k != "id":
                    r[k] = int(r[k])
            for m in "RS":
                r[m + "_same_code"] = training[m, r["step"], prompt(r)][name]
                r[m + "_old_good"] = r["verified"] * r[m + "_same_code"]
                r[m + "_old_bad"] = (1 - r["verified"]) * r[m + "_same_code"]
        for when in ("earlier", "future", "order"):
            for r in describe(visits, when):
                if (
                    r["model"] == "R-S"
                    and r["subset"] == "all"
                    and r["metric"] in ("same_code", "old_good", "old_bad")
                ):
                    periods.append(dict(match=name, **r))
    return scores, pairs, periods


def faulty():
    flags = screen()
    old = {prompt(r): r for r in table(ARCH / "first.csv")}
    a, b = [
        {r["program"]: r["statuses"] for r in table(ARCH / f"checks{suffix}.csv")}
        for suffix in ("", "-repeat")
    ]
    bad = []
    for r in table(PROBE / "prompts.csv"):
        if int(r["R_old_bad"]) and int(r["exposed"]):
            q = prompt(r)
            h = old[q]["program"]
            z, w = a[h], b[h]
            assert h == r["archive"] and int(old[q]["small"]) == int(set(z) == {"P"})
            index = z.find("W") + 1
            kind = (
                "wrong" if index else ("small_pass" if set(z) == {"P"} else "execution")
            )
            bad.append(
                dict(
                    id=q[0],
                    show=q[1],
                    program=h,
                    steps=r["steps"],
                    risk=flags.get(q[0], ""),
                    S_verified=r["S_intersection"],
                    S_same=r["S_same_code"],
                    public=old[q]["public"],
                    strict=old[q]["strict"],
                    kind=kind,
                    status=z,
                    repeat=w,
                    first_wrong=index or "",
                )
            )
    assert len(bad) == 20
    bad.sort(key=lambda r: (int(r["steps"].split()[0]), r["id"], r["show"]))
    eligible = [
        r
        for r in bad
        if not r["risk"] and r["kind"] == "wrong" and int(r["S_verified"])
    ]
    assert eligible[0]["id"] == "train609"
    print(
        "repeated failures",
        Counter(r["kind"] for r in bad),
        "eligible",
        len(eligible),
        "primary",
        eligible[0]["id"],
    )
    return bad


def main():
    _, _, _, bank = load()
    sig = {k: identity(v) for k, v in bank.items()}
    assert len(sig) == 420 and all(sig.values())
    bad = faulty()
    probes = probe_signatures(sig)
    times = training_signatures(sig)
    summary, paired, window = report(probes, times)
    paths = {}
    for name, rows in (
        ("failed-repeats", bad),
        ("probe", probes),
        ("visits", times),
        ("contrasts", summary),
        ("within", paired),
        ("timing", window),
    ):
        p = DEST / (name + ".csv")
        write_csv(p, rows, freeze=True)
        paths[name] = sha(p)
    save(
        DEST / "audit.json",
        dict(
            design=sha(DESIGN),
            files=paths,
            exposure=sha(PROBE / "prompts.csv"),
            timing=sha(TIME / "visits.csv"),
        ),
        freeze=True,
    )


if __name__ == "__main__":
    main()
