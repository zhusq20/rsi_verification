"""Build additional Codeforces test items, without using any model outputs."""

import json, sys, re, random
from pathlib import Path
from collections import Counter
from pairs import load, save, sha
from codeforces_pairs import COLUMNS, EXCLUDE, bounds, pair, unique, REVISION
import pyarrow.parquet as pq


def source(folder):
    for line in Path(__file__).with_name("codeforces.sha256").read_text().splitlines():
        h, name = line.split()
        p = folder / name
        assert sha(p) == h
        for batch in pq.ParquetFile(p).iter_batches(64, columns=COLUMNS):
            for q in batch.to_pylist():
                if (
                    q["executable"]
                    and not q["generated_checker"]
                    and q["input_mode"] == "stdio"
                    and not q["interaction_format"]
                    and "interactive" not in (q["tags"] or [])
                    and all(
                        q[k]
                        for k in (
                            "description",
                            "input_format",
                            "output_format",
                            "official_tests",
                        )
                    )
                ):
                    yield q


def candidate(q):
    s, o = q["input_format"], q["output_format"]
    body = (
        q["description"].strip()
        + "\n\nInput\n\n"
        + s.strip()
        + "\n\nOutput\n\n"
        + o.strip()
    )
    if not q["rating"] or q["rating"] > 2200 or q["id"] in EXCLUDE:
        return
    if re.search(
        r"test\s*case|multiple tests|each test|number of tests|several tests|absolute error|relative error|interactive|case.insensitive|any case|upper or lower|uppercase or lowercase|any letter case|any register|any order|any solution|any such|any valid|any one|any of|multiple answers|several answers|several solutions|arbitrary order|any point|(?:output|print|choose|give|find|write) any\b",
        s + " " + o,
        re.I,
    ):
        return
    if re.search(
        r"http|<img|<image|\.png|\.jpg|[а-яА-Я]|\b(picture|figure|image|illustration|samples?)\b|^\s*examples?\s*:?\s*$",
        body,
        re.I | re.M,
    ):
        return
    b = bounds(s)
    if not b:
        return
    var, lo, hi = b
    if var.lower() in ("t", "q") or re.search(
        r"number of (queries|tests|cases)", s[:135], re.I
    ):
        return
    seen = {}
    for i, t in enumerate(q["official_tests"][:220]):
        x = (t["input"] or "").strip().replace("\r\n", "\n")
        y = (t["output"] or "").strip().replace("\r\n", "\n")
        key = tuple(x.split())
        if (
            not key
            or not y
            or not re.fullmatch(r"[0-9]{1,19}", key[0])
            or int(key[0]) < lo
        ):
            return
        if max(len(x), len(y)) > 1000:
            continue
        if seen.setdefault(key, (i, x, y, int(key[0])))[2].split() != y.split():
            return
    tests = list(seen.values())
    if len(tests) < 8:
        return
    if all(re.fullmatch(r"-?\d+", t[2]) for t in tests):
        kind = "integer"
    elif all(all(re.fullmatch(r"-?\d+", v) for v in t[2].split()) for t in tests):
        kind = "integers"
    elif all(re.fullmatch(r"[a-zA-Z0-9_-]+", t[2]) for t in tests):
        kind = "token"
    else:
        return
    a = next((t for t in tests if lo + 2 <= t[3] < hi), None)
    b = next((t for t in tests if t[3] == lo), None)
    if a is None or b is None:
        return
    four = [a, b] + [t for t in tests if t not in (a, b)][:2]
    use = four + random.Random("audit-v1-" + q["id"]).sample(
        [t for t in tests if t not in four], 4
    )
    return dict(
        id="cf-" + q["id"].replace("/", "-"),
        cf_id=q["id"],
        title=q["title"],
        rating=q["rating"],
        variable=var,
        lower=lo,
        cap=hi,
        kind=kind,
        original_filter=bool(pair(q)) and q["rating"] <= 1800,
        inline=bool(re.search(r"\bexamples?\b", body, re.I)),
        prompt=body,
        indices=[t[0] for t in use],
        tests=[[t[1], t[2]] for t in use],
    )


def build(data):
    old = {q["cf_id"]: q for part in ("train", "eval") for q in load(part)}
    previous = []
    new = []
    for q in data:
        if q["id"] in old:
            r = old[q["id"]]
        elif not (r := candidate(q)):
            continue
        meta = {k: q[k] for k in ("title", "description", "id", "aliases")}
        (previous if q["id"] in old else new).append((meta, r))
    assert len(old) == len(previous) == 500
    random.Random(1226).shuffle(new)
    new.sort(key=lambda x: x[1]["rating"])
    rows = list(unique(previous + new))
    assert {r["cf_id"] for r in rows[:500]} == set(old)
    rows = rows[500:]
    assert not set(old) & {q["cf_id"] for q in rows}
    assert len(
        {
            re.sub(r"\d+", "#", "".join(q["prompt"].lower().split()))
            for q in list(old.values()) + rows
        }
    ) == 500 + len(rows)
    print(
        len(new),
        len(rows),
        Counter(q["kind"] for q in rows),
        Counter(q["rating"] for q in rows),
    )
    return rows


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    rows = build(source(folder))
    save(Path(sys.argv[2]), rows)
