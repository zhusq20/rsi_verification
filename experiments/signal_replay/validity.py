"""Screen simple format problems without changing previously defined training or tests."""

from collections import Counter, defaultdict
import argparse
import re
from statistics import mean
from codecontests_source import CACHE, panels, read_shard, source_files, normalize
from diagnostics import RESULTS, cluster, grade_weights, table, write_csv
from extended_report import effect, question_order
from diagnostics import CONTRASTS
from selection import read

ROOT = RESULTS / "validity"
ALTERNATIVES = re.compile(
    r"(?:print|output) (?:any (?:one |such |possible |valid |of |combination|answer|solution|way)|one (?:way|such|possible|valid)|(?:a|the) (?:possible|valid) (?:answer|solution))|multiple (?:correct |possible |valid )?(?:ways|answers|solutions|outputs)|many (?:answers|solutions)",
    re.I,
)
TOLERANCE = re.compile(
    r"(?:absolute|relative) error|(?:error|tolerance) (?:of|within|less than|at most)|(?:decimal places|digits after the decimal point)",
    re.I,
)
FLOAT = re.compile(r"(?<!\S)[+-]?(?:\d*\.\d+|\d+\.)[eE]?[+-]?\d*(?!\S)")


def grids(k, x):
    """A narrow check for #/. block sizes. train1004 has two square blocks."""
    lines = x.rstrip("\r\n").splitlines()
    if len(lines) < 2 or not re.fullmatch(r"\d+ +\d+", lines[0]):
        return None
    payload = "".join(lines[1:])
    if not payload or not set(payload) <= set(".#"):
        return None
    h, w = map(int, lines[0].split())
    widths = [h] * h + [w] * w if k == "train1004" else [w] * h
    return int(list(map(len, lines[1:])) != widths)


def clean(pairs, fix=False):
    return {
        (normalize(re.sub(r"\s+SAMPLE\s*$", "", x) if fix else x), normalize(y))
        for x, y in pairs
    }


def sources():
    data = panels()
    lookup = defaultdict(dict)
    index = read(CACHE / "index.json")
    for entry in index:
        lookup[entry["shard"]][entry["row"]] = entry
    files = source_files()
    result = []
    for s in sorted(lookup):
        rows = read_shard(s, files[s], ["name", "description", "public_tests"])
        for i, r in sorted(lookup[s].items()):
            k = r["id"]
            panel, q = data[k]
            tests = rows[i]["public_tests"]
            pairs = list(zip(tests["input"], tests["output"], strict=True))
            a, b, bs = clean(q["examples"]), clean(pairs), clean(pairs, True)
            assert (a == b) == bool(r["public_same"]) and (a <= b) == bool(
                r["public_subset"]
            )
            status = (
                "match"
                if a == b
                else (
                    "sample_suffix"
                    if a == bs
                    else (
                        "subset"
                        if a < b
                        else ("subset_after_suffix" if a < bs else "other")
                    )
                )
            )
            raw = [grids(k, x) for x, y in q["examples"]]
            t = normalize(q["prompt"])
            risk = int(bool(ALTERNATIVES.search(t)))
            numeric = int(
                bool(
                    TOLERANCE.search(t)
                    or any(FLOAT.search(y) for x, y in q["examples"])
                )
            )
            malformed = sum(j == 1 for j in raw)
            row = dict(
                panel=panel,
                id=k,
                n_public=len(a),
                n_upstream=len(b),
                match=status,
                checked_grid=sum(j is not None for j in raw),
                malformed=malformed,
                multiple=risk,
                numeric=numeric,
                flag=int(bool(risk or numeric or malformed)),
            )
            result.append(row)
    assert len(result) == len(data)
    write_csv(ROOT / "source.csv", result)
    print(Counter((r["panel"], r["match"]) for r in result))
    for status in ("malformed", "multiple", "numeric"):
        print(status, [r["id"] for r in result if r[status]])
    print("unclassified", [r["id"] for r in result if r["match"] == "other"])


def bank():
    panels_cache = panels()
    flags = {r["id"] for r in table(ROOT / "source.csv") if int(r["flag"])}
    records = table(RESULTS / "fixed-A/prompt_weights.csv")
    events = table(RESULTS / "fixed-A/events.csv")
    report = []
    for exclusion, reject in [
        ("none", set()),
        ("grid2748", {"train2748"}),
        ("grid2748_color3928", {"train2748", "train3928"}),
        ("flagged", flags),
    ]:
        data = {(r["id"], int(r["show"])): r for r in records if r["id"] not in reject}
        t = {
            k: dict(strict=int(v["strict"]), public=int(v["public"]))
            for k, v in data.items()
        }
        steps = defaultdict(set)
        rows = [e for e in events if e["id"] not in reject]
        for e in rows:
            k = e["id"], int(e["show"])
            if int(e["covered"]):
                assert k in t
                steps[int(e["step"])].add(k)
        old = {k: float(v["target_expected"]) for k, v in data.items()}
        new = Counter()
        for i in range(301, 401):
            new.update(grade_weights(t, steps[i]))
        if not reject:
            assert all(abs(new[k] - old[k]) < 1e-8 for k in t)
        for method, weights in [("renormalize", old), ("reallocate", new)]:
            for field in ("strict", "public"):
                subset = {
                    k: d
                    for k, d in t.items()
                    if field == "strict" or len(panels_cache[k[0]][1]["examples"]) > 2
                }
                a = {k: weights[k] for k in subset}
                b = dict.fromkeys(subset, 1.0)
                c = {k: int(data[k]["covered"]) for k in subset}
                stats = cluster(a, b, subset, field)
                row = dict(
                    exclusion=exclusion,
                    method=method,
                    outcome=field,
                    bank=len(b),
                    events=len(rows) if field == "strict" else "",
                    requested=sum(c.values()),
                    requested_pass=sum(c[k] * subset[k][field] for k in c),
                    retained_slots=sum(a.values()),
                    uniform_pct=mean(d[field] for d in subset.values()) * 100,
                    priority_pct=sum(a[k] * subset[k][field] for k in subset)
                    / sum(a.values())
                    * 100,
                    **stats,
                )
                report.append(row)
                if field == "strict" and method == "reallocate":
                    print(row)
    write_csv(ROOT / "archive.csv", report)


def endpoints(stage):
    source = {r["id"]: r for r in table(ROOT / "source.csv")}
    rows = table(RESULTS / f"upstream/expanded-{stage}.csv")
    output = []
    for panel in ("original", "supplement"):
        for keep, pred in [
            ("all", lambda r: True),
            ("screened", lambda r: not int(r["flag"])),
            ("matched_public", lambda r: r["match"] == "match"),
        ]:
            eligible = {k for k, v in source.items() if v["panel"] == panel and pred(v)}
            for f in ("strict", "expanded"):
                for a, b in [("D", "B")] if stage == "early" else CONTRASTS:

                    def scores(m):
                        return {
                            (r["id"], r["seed"]): int(r[f])
                            for r in rows
                            if r["model"] == m and r["id"] in eligible
                        }

                    p, q = scores(a), scores(b)
                    assert set(p) == set(q) and {x for x, s in p} == eligible
                    diff = defaultdict(list)
                    for k in p:
                        diff[k[0]].append(p[k] - q[k])
                    x = [mean(diff[t]) for t in question_order(diff, stage, panel)]
                    row = dict(
                        panel=panel,
                        retain=keep,
                        outcome=f,
                        a=a,
                        b=b,
                        n=len(p),
                        left=sum(p.values()),
                        right=sum(q.values()),
                        **effect(x),
                    )
                    output.append(row)
                    if a + b in {"TR", "DB"} and f == "strict":
                        print(row)
    write_csv(ROOT / f"{stage}.csv", output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("screen", "archive", "early", "pilot"))
    a = p.parse_args()
    if a.stage == "screen":
        sources()
    elif a.stage == "archive":
        bank()
    else:
        endpoints(a.stage)
