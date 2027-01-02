"""Expanded-test counts and matched differences. Does not run any generated program."""

import argparse
from collections import defaultdict, Counter
from statistics import mean

import numpy as np
from codecontests_source import DEST
from diagnostics import RESULTS, cluster, table, write_csv
from diagnostics import CONTRASTS, SCORES
from selection import sha, read

ARCHIVE = RESULTS / "archive"


def question_order(keys, stage, panel):
    """Use the primary order for every subset of the pilot, keeping identical draws paired."""
    if stage == "early":
        return sorted(keys)
    assert stage == "pilot"
    keys = set(keys)
    ordered = [
        r["id"]
        for r in table(SCORES / f"{panel}.csv")
        if r["model"] == "A" and r["id"] in keys
    ]
    assert set(ordered) == keys and len(ordered) == len(keys)
    return ordered


def effect(matched):
    n = len(matched)
    rng = np.random.default_rng(42200)
    diffs = np.array(matched) * 100.0
    sim = np.concatenate(
        [diffs[rng.integers(n, size=(500, n))].mean(1) for _ in range(40)]
    )
    low, high = np.percentile(sim, [2.5, 97.5])
    return dict(tasks=n, diff_pp=diffs.mean(), lo=low, hi=high)


def endpoints(rows, mode):
    summaries = []
    results = []
    for panel in ("original", "supplement"):
        for metric in ("strict", "expanded", "private_pass"):
            subset = [r for r in rows if r["panel"] == panel and r[metric] != ""]
            arms = sorted({r["model"] for r in subset})
            seeds = sorted({int(r["seed"]) for r in subset})
            assert seeds == ([42, 142, 242] if mode == "early" else [42])
            by = {}
            for arm in arms:
                data = {
                    (r["id"], int(r["seed"])): int(r[metric])
                    for r in subset
                    if r["model"] == arm
                }
                tasks = question_order({k[0] for k in data}, mode, panel)
                n = len(tasks)
                assert (
                    n
                    == (
                        {"original": 26, "supplement": 44}
                        if metric == "private_pass"
                        else {"original": 214, "supplement": 256}
                    )[panel]
                )
                assert len(data) == n * len(seeds)
                by[arm] = data
                for seed in [*seeds, "all"]:
                    values = [
                        v for (k, s), v in data.items() if seed == "all" or s == seed
                    ]
                    summaries.append(
                        dict(
                            panel=panel,
                            metric=metric,
                            model=arm,
                            seed=seed,
                            tasks=n,
                            pairs=len(values),
                            passes=sum(values),
                            pct=100 * mean(values),
                        )
                    )
            for a, b in [("D", "B")] if mode == "early" else CONTRASTS:
                assert set(by[a]) == set(by[b])
                diffs = {k: by[a][k] - by[b][k] for k in by[a]}
                grouped = [mean(diffs[k, s] for s in seeds) for k in tasks]
                row = dict(
                    panel=panel,
                    metric=metric,
                    left=a,
                    right=b,
                    **effect(grouped),
                    observations=len(diffs),
                    left_total=sum(by[a].values()),
                    right_total=sum(by[b].values()),
                    left_only=sum(v == 1 for v in diffs.values()),
                    right_only=sum(v == -1 for v in diffs.values()),
                )
                results.append(row)
                if metric != "strict" and a + b in ("TR", "DB"):
                    print(
                        panel,
                        metric,
                        a,
                        b,
                        row["left_total"],
                        row["right_total"],
                        row["tasks"],
                        *[round(row[k], 2) for k in ("diff_pp", "lo", "hi")],
                    )
    write_csv(DEST / f"{mode}-summary.csv", summaries)
    write_csv(DEST / f"{mode}-contrasts.csv", results)


def historical(rows):
    checked = {r["program"]: r for r in rows}
    assert len(checked) == 5889
    all_rows = table(ARCHIVE / "candidates.csv")
    tracks = []
    for old in table(ARCHIVE / "trajectories.csv"):
        name = old["trajectory"]
        bank = [r for r in all_rows if r["trajectory"] == name and int(r["first"])]
        assert len(bank) == int(old["bank"])
        expected = {}
        requested = Counter()
        scores = {}
        for r in bank:
            k = r["id"], int(r["show"])
            q = checked[r["program"]]
            assert k[0] == q["id"]
            expected[k] = float(r["expected_slots"])
            requested[k] = int(r["requests"])
            scores[k] = {"strict": int(q["expanded"])}
        p = sum(r["strict"] for r in scores.values())
        passed = sum(scores[k]["strict"] * v for k, v in requested.items())
        good = sum(scores[k]["strict"] * v for k, v in expected.items())
        stats = cluster(expected, dict.fromkeys(expected, 1.0), scores)
        row = dict(
            trajectory=name,
            archived=len(scores),
            uniform_pass=p,
            requests=requested.total(),
            request_pass=passed,
            slots=200,
            priority_pass=good,
            **stats,
        )
        tracks.append(row)
        if name == "A-42":
            print(row)
    write_csv(DEST / "expanded-trajectories.csv", tracks)
    events = table(RESULTS / "fixed-A/events.csv")
    candidates = table(ARCHIVE / "earlier-candidates.csv") + [
        r for r in all_rows if r["trajectory"] == "A-42"
    ]
    windows = []
    for r in table(ARCHIVE / "windows.csv"):

        def key(x):
            return x["id"], (int(x["show"]) if r["match"] == "exact" else None)

        bank = defaultdict(list)
        for c in candidates:
            if int(r["start"]) <= int(c["step"]) <= int(r["end"]):
                bank[key(c)].append(checked[c["program"]])
        events_in = [bank[key(e)] for e in events if key(e) in bank]
        assert len(events_in) == int(r["available"])
        out = {k: r[k] for k in ("start", "end", "match", "events", "available")}
        for field in ("strict", "expanded"):
            out[field + "_first"] = sum(int(rs[0][field]) for rs in events_in)
            out[field + "_any"] = sum(
                any(int(x[field]) for x in rs) for rs in events_in
            )
        assert all(out[k] == int(r[k]) for k in ("strict_first", "strict_any"))
        windows.append(out)
    write_csv(DEST / "expanded-windows.csv", windows)
    print(windows[0], windows[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["early", "archive", "pilot"])
    a = parser.parse_args()
    path = DEST / f"expanded-{a.mode}.csv"
    assert read(path.with_suffix(".json"))["outcomes"] == sha(path)
    data = table(path)
    assert all(int(r["expanded"]) <= int(r["strict"]) for r in data)
    if a.mode == "archive":
        historical(data)
    else:
        endpoints(data, a.mode)
