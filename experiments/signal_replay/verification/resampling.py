"""Reconstruct selection, execution, outcomes and paired contrasts for fresh attempts."""

from collections import defaultdict
from statistics import mean

from . import BASE, ROOT, PILOT, rows, obj, sha, total, matches
from .training import small_cases


DEST = ROOT / "train-small/resampling"
PLANS = {"base": "RESAMPLE", "fresh": "RESAMPLE_REPEAT", "second": "SECOND_EXAMPLE"}
STREAMS = ("842000000", "942000000", "1042000000")
MODES = {
    "base": ("repeat", "omit", "archive"),
    "fresh": ("repeat", "omit", "input"),
    "second": ("repeat", "advice", "both", "both_advice"),
}
COSTS = ("length", "double_passes", "draws", "invalid", "cutoff", "literal")
BINARY = (
    "joint",
    "public",
    "expanded",
    "strict",
    "small",
    "intersection",
    "all_checks",
    "unsupported",
    "any_strict",
    "any_small",
)


def event(r):
    return int(r["step"]), r["id"], int(r["show"])


def verify_runs(family, complete):
    path = DEST / family
    meta = obj(path / "design.json")
    raw = PILOT / ("resample" if family == "base" else family)
    log = obj(raw / "trajectory.json")
    protocol = BASE / "protocol"
    assert meta["spec"] == sha(protocol / (PLANS[family] + "_zh.md"))
    assert meta["small_spec"] == sha(protocol / "TRAIN_SMALL_zh.md")
    assert meta["small"] == sha(ROOT / "train-small/frozen.json")
    assert meta["sensitivity"] == sha(protocol / "TRAIN_SCREEN_zh.md")
    assert meta["task_list"] == sha(raw / "selection.csv")
    assert meta["trajectory"] == sha(raw / "trajectory.json")
    assert tuple(meta["modes"]) == MODES[family]
    origin = obj(PILOT / "resample/trajectory.json")
    assert (
        log["exact"]
        and log["online_hash"] == log["restored_hash"] == origin["online_hash"]
    )
    assert log["plan"] == origin["plan"] and log["protocol"] == meta["spec"]
    assert len(log["steps"]) == 100
    for i, (st, orig) in enumerate(
        zip(log["steps"], origin["steps"], strict=True), 301
    ):
        assert int(st["step"]) == i and all(
            st[f] == orig[f] for f in ("batch", "norm", "observations")
        )
        assert len(st["draws"]) == (2 if family == "base" else 9)
    if complete:
        recheck = obj(raw / "pair-recheck.json")
        assert recheck["metadata"] == meta["trajectory"]
        count = recheck["counts"]
        assert count["programs"] == 905 * (8 if family == "base" else 36)
        assert count["cases"] == 2 * count["valid"]
        assert (
            sum(
                (v["old"] == ["pass", "pass"]) != (v["new"] == ["pass", "pass"])
                for v in recheck["changes"]
            )
            == count["joint_changes"]
        )
        assert (
            sum(
                sum(x != y for x, y in zip(v["old"], v["new"], strict=True))
                for v in recheck["changes"]
            )
            == count["changed"]
        )
    checks = []
    for suffix in ("", "-repeat"):
        mark = obj(path / f"check{suffix}.json")
        assert mark["inputs"] == sha(path / "design.json")
        assert mark["judgments"] == sha(raw / f"judgments{suffix}.csv")
        assert mark["observations"] == sha(path / f"observations{suffix}.csv")
        assert mark["small"] == sha(path / f"small{suffix}.json")
        checks.append(
            (
                {r["program"]: r for r in rows(raw / f"judgments{suffix}.csv")},
                rows(path / f"observations{suffix}.csv"),
                obj(path / f"small{suffix}.json"),
            )
        )
    (answers, observed, small), (again, repeat, small2) = checks
    assert (
        len(small) == int(meta["identities"])
        and answers.keys() == again.keys() == small.keys() == small2.keys()
    )
    assert (
        sorted(k for k, v in answers.items() if again[k] != v)
        == mark["judgments_changed"]
    )
    assert (
        sorted(k for k, v in small.items() if small2[k] != v) == mark["small_changed"]
    )
    assert [
        i for i, (a, b) in enumerate(zip(observed, repeat, strict=True)) if a != b
    ] == mark["values_changed"]
    assert sum(map(len, small2.values())) == mark["small_tests"]
    assert (
        sum(len(r["tests"] + r["generated_status"]) for r in again.values())
        == mark["tests"]
    )
    if family == "second":
        assert meta["repeat_source"] == sha(DEST / "fresh/observations.csv")
    return raw, answers, observed, small, mark["values_changed"]


def reconstruct(family, complete=True):
    raw, checks, observed, small, changes = verify_runs(family, complete)
    events = {event(r): r for r in rows(ROOT / "online-42-S/events.csv")}
    assert len(events) == 905
    ncases = small_cases()[0]

    def ok(t):
        return set(small[t]) == {"P"}

    modes = MODES[family]
    streams = ("742000000",) if family == "base" else STREAMS
    selected = {
        (event(r), r.get("stream", "742000000")): r for r in rows(raw / "selection.csv")
    }
    assert selected.keys() == {(e, s) for e in events for s in streams}
    comparison = {}
    if family == "second":
        comparison = {
            (event(r), r["stream"]): r
            for r in rows(DEST / "fresh/observations.csv")
            if r["mode"] == "repeat"
        }
    first = set()
    used = set()
    for r in observed:
        key = (event(r), r["stream"])
        z = selected[key]
        for f in ("covered", "direct"):
            assert r[f] == z[f] == events[event(r)][f]
        m = r["mode"]
        if m == "repeat" and family == "second":
            assert comparison.pop(key) == r
            continue
        assert r["program"] == z[m + "_first"] and r["slot"] == z[m + "_slot"]
        assert all(r[f] == z[m + "_" + f] for f in COSTS)
        assert int(r["draws"]) == (int(r["covered"]) if m == "archive" else 4)
        h = r["program"]
        tags = z[m + "_candidates"].split()
        assert h == next(iter(tags), "") and len(tags) == int(r["double_passes"])
        assert int(r["joint"]) == int(bool(tags)) == int(z[m + "_joint"])
        assert all(checks[t]["id"] == r["id"] for t in tags)
        used.update(tags)
        if h:
            first.add(h)
        for f in ("strict", "expanded", "public"):
            assert int(r[f]) == (int(checks[h][f]) if h else 0)
        assert int(r["small"]) == int(bool(h) and ok(h))
        assert int(r["intersection"]) == int(r["small"]) * int(r["strict"])
        assert int(r["all_checks"]) == int(r["small"]) * int(r["expanded"])
        assert int(r["unsupported"]) == int(r["joint"]) - int(r["strict"])
        assert int(r["any_strict"]) == int(any(int(checks[t]["strict"]) for t in tags))
        assert int(r["any_small"]) == int(
            any(int(checks[t]["strict"]) and ok(t) for t in tags)
        )
    assert not comparison and used == checks.keys()
    for h, q in checks.items():
        assert len(small[h]) == ncases[q["id"]]
        assert int(q["strict"]) == int(set(q["tests"]) == {"P"})
        assert int(q["public"]) == int(set(q["tests"][:-10]) == {"P"})
        if h in first:
            assert int(q["expanded"]) == int(
                int(q["strict"])
                and q["generated_status"] == "P" * int(q["generated_n"])
            )
        else:
            assert q["expanded"] == ""
    data = defaultdict(dict)
    for r in observed:
        data[event(r)][r["mode"], r["stream"]] = r
    assert data.keys() == events.keys() and len(observed) == 905 * len(streams) * len(
        modes
    )
    assert all(
        obj.keys() == {(m, s) for m in modes for s in streams} for obj in data.values()
    )
    report = aggregate(family, data, events, streams)
    return dict(changes=len(changes), checks=len(checks), counts=report)


def aggregate(family, data, events, streams):
    path = DEST / family
    flags = {
        r["id"] for r in rows(ROOT / "tracked/controls/paths.csv") if int(r["risk"])
    }
    assert len(flags) == 28
    groups = {
        "all": list(data),
        "screened": [e for e in data if e[1] not in flags],
        "covered": [e for e in data if int(events[e]["covered"])],
        "absent": [e for e in data if not int(events[e]["covered"])],
        "direct": [e for e in data if int(events[e]["direct"]) == 4],
        "other": [e for e in data if int(events[e]["direct"]) != 4],
    }
    for table in ("summary", "pooled", "contrasts"):
        for r in rows(path / (table + ".csv")):
            subset = groups[r["stratum"]]
            n = len(subset)
            assert n == int(r["events"]) and len({e[1] for e in subset}) == int(
                r["tasks"]
            )
            if table == "summary":
                m = r["mode"]
                ss = streams if r["stream"] == "mean" else [r["stream"]]
                items = [data[e][m, s] for e in subset for s in ss]
                for f in (*BINARY, *COSTS):
                    matches(total(items, f) / len(ss), r[f])
            elif table == "pooled":
                m = r["mode"]
                assert int(r["answers_per_visit"]) == (
                    1 if m == "archive" else 4 * len(streams)
                )
                picked = [
                    next(
                        (data[e][m, s] for s in streams if int(data[e][m, s]["joint"])),
                        {},
                    )
                    for e in subset
                ]
                for f in (
                    "joint",
                    "strict",
                    "public",
                    "expanded",
                    "intersection",
                    "all_checks",
                ):
                    assert sum(int(t.get(f, 0)) for t in picked) == int(r[f])
                for f in ("any_strict", "any_small"):
                    assert sum(
                        any(int(data[e][m, s][f]) for s in streams) for e in subset
                    ) == int(r[f])
            else:
                f = r["metric"]
                positive, negative = (
                    [["both_advice", "repeat"], ["both", "advice"]]
                    if r["contrast"] == "interaction"
                    else [[m] for m in r["contrast"].split("-")]
                )
                by = defaultdict(list)
                for e in subset:
                    for s in streams:
                        a, b = [
                            sum(int(data[e][m, s][f]) for m in p)
                            for p in (positive, negative)
                        ]
                        by[e[1]].append(a - b)
                delta = [v for g in by.values() for v in g]
                scale = 100 if f in BINARY else 1
                matches(scale * mean(delta), r["diff"])
                matches(scale * mean(mean(g) for g in by.values()), r["per_task"])
                assert sum(v > 0 for v in delta) == int(r["higher"])
                assert sum(v < 0 for v in delta) == int(r["lower"])
    result = {}
    for m in MODES[family]:
        g = [data[e][m, s] for e in data for s in streams]
        result[m] = [
            total(g, f)
            for f in ("joint", "strict", "intersection", "all_checks", "any_small")
        ]
    if family == "fresh":
        assert [result[m][1] for m in MODES[family]] == [29, 51, 44]
    return result
