"""How often do the observed scoring paths resemble the opening game?"""

from collections import defaultdict
from itertools import groupby

from credit_check import ROOT, SPEC, FOLDER
from diagnostics import RESULTS, table, write_csv
from freeze import SEED
from selection import read, save, sha


PROBE = RESULTS / "train-small/probe"
TARGET = RESULTS / "tracked/controls/paths.csv"
PAIR = (
    "paired",
    "same_source",
    "same_step",
    "same_source_step",
    "after_first",
    "end_source",
)
W_STATES = ("no_pass", "shown_credit", "missed", "tied")
OUTCOMES = ("neither", "W_only", "S_only", "both")


def access():
    frozen = read(ROOT / "frozen.json")
    assert frozen["training"] == sha(FOLDER / "training.json") and frozen[
        "plan"
    ] == sha(SPEC)
    assert frozen["answers"] == sha(ROOT / "answers.csv")
    paths = [ROOT / "frozen.json", TARGET]
    for suffix in ("", "-repeat"):
        f = ROOT / f"checks{suffix}.json"
        meta = read(f)
        assert meta["frozen"] == sha(ROOT / "frozen.json") and meta["checks"] == sha(
            f.with_suffix(".csv")
        )
        paths.append(f)
    answers = table(ROOT / "answers.csv")
    scores = {r["program"]: r for r in table(ROOT / "checks.csv")}
    assert len(scores) == frozen["identities"]
    cohort = {r["id"]: r for r in table(TARGET)}
    extra = [PROBE / "WUM"] if SEED == 42 else [PROBE / f"s{SEED}/SWUM"]
    ends = defaultdict(dict)
    for loc in [PROBE / "ASRT", *extra]:
        f = loc / "scores.csv"
        assert read(f.with_suffix(".json"))["file"] == sha(f)
        paths.append(f)
        for r in table(f):
            if r["model"] not in (
                "AWS" if SEED == 42 else ("A" if loc == PROBE / "ASRT" else "WS")
            ):
                continue
            tag = r["id"], int(r["show"])
            m = r["model"]
            assert tag not in ends[m]
            ends[m][tag] = r
    assert len(ends) == 3 and len(cohort) == 400 and len(ends["W"]) == 800
    assert ends["A"].keys() == ends["W"].keys() == ends["S"].keys()
    return answers, scores, ends, cohort, paths


def anatomy(rows, scores, metric):
    events = defaultdict(list)
    visits = defaultdict(int)
    for (m, t, j), data in groupby(
        rows, lambda r: (r["model"], int(r["step"]), int(r["group"]))
    ):
        g = list(data)
        assert len(g) == 4
        tag = g[0]["id"], int(g[0]["show"])
        visits[m, tag] += 1
        a, b = [sum(int(r[f]) for r in g) for f in ("shown", "joint")]
        assert 0 <= b <= a <= 4
        for r in g:
            h = r["program"]
            assert (r["id"], int(r["show"])) == tag and bool(h) == bool(int(r["joint"]))
            if not h or not int(scores[h][metric]):
                continue
            assert scores[h]["id"] == tag[0]
            kind = "ordinary" if a < 4 else "gain" if b < 4 else "flat"
            positive = int(float(r["advantage"]) > 0)
            assert positive == int(kind == "ordinary" or (kind == "gain" and m == "S"))
            events[m, tag].append((kind, t, h, positive))
    assert len(visits) == 1600 and set(visits.values()) == {4}
    return events


def combine(entries, tags, ends, cohort, metric, display):
    k = tags[0][0]
    meta = cohort[k]
    r = dict(
        metric=metric,
        id=k,
        show=display,
        initial=int(meta["confirmed"]),
        risk=int(meta["risk"]),
    )
    for m in "AWS":
        r[m] = int(any(int(ends[m][q][metric]) for q in tags))
    for m in "WS":
        e = [o for q in tags for o in entries[m, q]]
        r[m + "_sample"] = int(bool(e))
        r[m + "_positive"] = int(any(z for a, s, h, z in e))
        r[m + "_gain"] = int(any(a == "gain" for a, s, h, z in e))
        r[m + "_ordinary"] = int(any(a == "ordinary" for a, s, h, z in e))
        r[m + "_answers"] = len(e)
        r[m + "_positive_answers"] = sum(o[-1] for o in e)
    r["state"] = W_STATES[
        0 if not r["W_sample"] else 1 if r["W_positive"] else 2 if r["W_gain"] else 3
    ]
    r["outcome"] = OUTCOMES[r["S"] * 2 + r["W"]]
    pairs = []
    for q in tags:
        for a, t, h, _ in entries["W", q]:
            if a != "gain":
                continue
            for b, u, g, _ in entries["S", q]:
                if b == "gain":
                    pairs.append((t, h, u, g, ends["S"][q]["program"]))
    r["paired"] = int(bool(pairs))
    r["same_source"] = int(any(h == g for t, h, u, g, c in pairs))
    r["same_step"] = int(any(t == u for t, h, u, g, c in pairs))
    r["same_source_step"] = int(any(t == u and h == g for t, h, u, g, c in pairs))
    r["after_first"] = int(
        any(t == u and t > 301 and h == g for t, h, u, g, c in pairs)
    )
    r["end_source"] = int(any(h == g == c for t, h, u, g, c in pairs))
    assert r["after_first"] <= r["same_source_step"] <= r["same_source"] <= r["paired"]
    return r


def describe(data, metric, unit):
    results = []
    for name, subset in (
        ("all", data),
        ("initial", [r for r in data if r["initial"]]),
        ("start_fail", [r for r in data if not r["A"]]),
        ("screened", [r for r in data if not r["risk"]]),
    ):
        for outcome in ("all", *OUTCOMES):
            members = [r for r in subset if outcome == "all" or r["outcome"] == outcome]
            desc = dict(
                seed=SEED,
                metric=metric,
                unit=unit,
                subset=name,
                outcome=outcome,
                n=len(members),
                tasks=len({r["id"] for r in members}),
            )
            for f in (
                "A",
                "W",
                "S",
                "W_sample",
                "W_positive",
                "W_gain",
                "W_ordinary",
                "S_sample",
                "S_positive",
                "S_gain",
                "S_ordinary",
                *PAIR,
                "W_answers",
                "S_answers",
                "W_positive_answers",
                "S_positive_answers",
            ):
                desc[f] = sum(r[f] for r in members)
            for stage in W_STATES:
                ss = [r for r in members if r["state"] == stage]
                desc[stage] = len(ss)
                desc["net_" + stage] = sum(r["S"] - r["W"] for r in ss)
            desc["net"] = desc["S"] - desc["W"]
            assert sum(desc[a] for a in W_STATES) == desc["n"]
            assert sum(desc["net_" + a] for a in W_STATES) == desc["net"]
            results.append(desc)
    return results


def main():
    rows, scores, ends, cohort, files = access()
    details, questions, summary = [], [], []
    for f in ("intersection", "strict"):
        entries = anatomy(rows, scores, f)
        q = [
            combine(entries, [(k, v)], ends, cohort, f, v)
            for k in sorted(cohort)
            for v in (0, 1)
        ]
        z = [
            combine(entries, [(k, 0), (k, 1)], ends, cohort, f, "both")
            for k in sorted(cohort)
        ]
        summary.extend(describe(q, f, "prompt"))
        summary.extend(describe(z, f, "question"))
        details.extend(q)
        questions.extend(z)
    result = {}
    for name, series in (
        ("summary", summary),
        ("prompts", details),
        ("questions", questions),
    ):
        filename = ROOT / (name + ".csv")
        write_csv(filename, series, freeze=True)
        result[filename.name] = sha(filename)
    save(
        ROOT / "report.json",
        dict(
            seed=SEED,
            inputs={str(f.relative_to(RESULTS)): sha(f) for f in files},
            outputs=result,
        ),
        freeze=True,
    )
    for r in summary:
        if (
            r["subset"] == "all"
            and r["unit"] == "prompt"
            and r["outcome"] in ("S_only", "W_only", "all")
        ):
            print(
                r["metric"],
                r["outcome"],
                r["n"],
                "W states",
                [r[s] for s in W_STATES],
                "S sample, positive, gain",
                *[r["S_" + k] for k in ("sample", "positive", "gain")],
                "paired",
                [r[k] for k in PAIR],
            )


if __name__ == "__main__":
    main()
