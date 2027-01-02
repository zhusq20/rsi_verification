"""Select a fresh common panel using only statements, metadata and official I/O."""

import hashlib
import os
from pathlib import Path
import random
import re
import sys
from collections import Counter
from itertools import combinations

from freeze import RUNS
from selection import jsonl, read, records, sha, save

HERE = Path(__file__).resolve().parent
BASE = RUNS / "p0-codecontests-replay-history01-s42"
DIR = RUNS / "ww01"
REV = "fbe3f6e903ee854eec2e69e9d96d0306cde59baf"
FIELDS = """id aliases title rating description input_format output_format examples
official_tests interaction_format tags generated_checker executable input_mode""".split()
BODY = re.compile(
    r"(?i)\b(interactive|pictures?|figures?|illustrations?|diagrams?|pictured|samples?|sampleinput|sampleoutput|(?:the|first|second|third|given|following|above|below|see) examples?)\b|https?://|\.png|<img|<image|\[image|[а-яА-Я]"
)
OUTPUT = re.compile(
    r"(?i)\b(any|arbitrary|construct|possible answers|multiple answers|multiple solutions|different solutions|case.insensitive|regardless of|lowercase or uppercase|upper or lower|absolute error|relative error|real number|precision|rounding|tolerance|floating|instead of|acceptable|equally|in any order|one of)\b"
)
REVIEW_EXCLUDE = {"569/A", "611/A", "328/B", "349/B", "1015/B", "1028/C"}


def norm(x):
    return " ".join(x.split())


def digest(key):
    return hashlib.sha256(("WW01/" + key).encode()).hexdigest()


def aliases(q):
    return {q["id"], *(q.get("aliases") or [])}


def content(q, text):
    if (
        not (85 <= len(text) <= 6000)
        or BODY.search(text)
        or OUTPUT.search(q["output_format"])
    ):
        return "statement"
    public = {norm(t["input"] or "") for t in (q["examples"] or [])}
    seen, tests = {}, []
    for i, t in enumerate(q["official_tests"]):
        x, y = (
            (t[k] or "").replace("\r\n", "\n").strip("\n") for k in ("input", "output")
        )
        if (
            not x.strip()
            or not y.strip()
            or max(len(x), len(y)) > 8192
            or re.search(r"&[a-z#0-9]{2,7};|\.\.\.|…", x + y)
        ):
            continue
        nx, ny = norm(x), norm(y)
        if nx in public or (len(nx) > 4 and nx in norm(text)):
            continue
        if nx in seen:
            if seen[nx] != ny:
                return "conflict"
            continue
        if not re.fullmatch(r"-?\d+(?:\s+-?\d+)*", ny):
            return "output"
        seen[nx] = ny
        tests.append((i, [x + "\n", y + "\n"]))
    if len(tests) < 10:
        return "few"
    short = [(i, t) for i, t in tests if len(t[0]) + len(t[1]) <= 400]
    if len({norm(t[1]) for i, t in short}) < 3:
        return "examples"
    rng = random.Random("ww01/" + q["id"])
    rng.shuffle(short)

    # Keep selection independent of displayed order. Match example lengths.
    def scale(triple):
        lengths = [sum(len(norm(v)) for v in t) for i, t in triple]
        return max(lengths) - min(lengths)

    triple = min(
        (t for t in combinations(short, 3) if len({norm(v[1]) for i, v in t}) == 3),
        key=scale,
    )
    abc = sorted(triple, key=lambda x: digest(q["id"] + str(x[0])))
    audit = rng.sample([t for t in tests if t not in abc], 7)
    return dict(
        id="cf-" + q["id"].replace("/", "-"),
        cf_id=q["id"],
        rating=q["rating"],
        title=q["title"],
        aliases=sorted(aliases(q)),
        body=text,
        indices=[i for i, t in abc + audit],
        tests=[t for i, t in abc + audit],
    )


def census():
    import pyarrow.parquet as pq
    from pool import previous, OMIT, CF

    used, old, hashes, prior, idx = previous()
    manifest = read(BASE / "census.json")
    assert (
        hashes == manifest["history"] and sha(BASE / "pool.jsonl") == manifest["pool"]
    )
    for name in ("pool", "panel"):
        f = BASE / f"{name}.jsonl"
        hashes[str(f.relative_to(RUNS))] = sha(f)
        for q in records(f):
            used.add(q["id"])
            old.update(q.get("aliases", []))
            prior.add(q["body"], True)
    for sub in ("", "supplement/"):
        f = RUNS / "p0-codecontests-replay-relapse01-s42" / sub / "p0-roster.jsonl"
        hashes[str(f.relative_to(RUNS))] = sha(f)
        for q in records(f):
            used.add(q["id"])
            old.update(aliases(idx[q["cf_id"]]))
    counts, eligible, sources = Counter(), [], {}
    for line in (
        (HERE.parent / "boundary_rl/codeforces.sha256").read_text().splitlines()
    ):
        expected, name = line.split()
        f = CF / name
        assert sha(f) == expected
        sources[name] = expected
        for b in pq.ParquetFile(f).iter_batches(48, columns=FIELDS, use_threads=False):
            for q in b.to_pylist():
                if not q["rating"] or not 800 <= q["rating"] <= 2500:
                    counts["rating"] += 1
                    continue
                if (
                    aliases(q) & (old | OMIT | REVIEW_EXCLUDE)
                    or "cf-" + q["id"].replace("/", "-") in used
                ):
                    counts["excluded"] += 1
                    continue
                if (
                    not q["executable"]
                    or q["generated_checker"]
                    or q["input_mode"] != "stdio"
                    or q["interaction_format"]
                    or "interactive" in (q["tags"] or [])
                    or not all(
                        q[k]
                        for k in (
                            "description",
                            "input_format",
                            "output_format",
                            "official_tests",
                        )
                    )
                ):
                    counts["format"] += 1
                    continue
                text = (
                    q["description"].strip()
                    + "\n\nInput\n\n"
                    + q["input_format"].strip()
                    + "\n\nOutput\n\n"
                    + q["output_format"].strip()
                )
                record = content(q, text)
                if isinstance(record, str):
                    counts[record] += 1
                    continue
                if not prior.add(text):
                    counts["similar"] += 1
                    continue
                old.update(aliases(q))
                eligible.append(record)
                counts["accepted"] += 1
    print(counts, Counter(q["rating"] for q in eligible))
    jsonl(DIR / "candidates.jsonl", eligible)
    save(
        DIR / "census.json",
        dict(
            history=hashes,
            counts=counts,
            revision=REV,
            source=sources,
            candidates=sha(DIR / "candidates.jsonl"),
        ),
        freeze=True,
    )


def variants(r, anchor):
    a, b, c, *audit = r["tests"]
    for mode in ("one", "two"):
        for j, (current, other) in enumerate(((b, c), (c, b))):
            if mode == "one":
                shown = [current]
                hidden = [other, a] + audit
            else:
                shown = [a, current] if anchor == 0 else [current, a]
                hidden = [other] + audit
            # Identical framing for both display counts.
            text = (
                r["body"]
                + "\n\nExamples"
                + "".join(
                    "\n\nInput\n\n"
                    + t[0].strip("\n")
                    + "\n\nOutput\n\n"
                    + t[1].strip("\n")
                    for t in shown
                )
            )
            yield dict(
                id=f"{r['id']}-{mode}-{j}", prompt=text, examples=shown, hidden=hidden
            )


def freeze():
    from rollout import prompt, AutoTokenizer
    from exclusions import EXCLUDE

    tok = AutoTokenizer.from_pretrained(os.environ["MODEL"])
    assert sha(DIR / "candidates.jsonl") == read(DIR / "census.json")["candidates"]
    roster, qs = [], []
    lengths = []
    filtered = []
    for q in sorted(records(DIR / "candidates.jsonl"), key=lambda q: digest(q["id"])):
        if q["cf_id"] in EXCLUDE:
            continue
        n = max(len(prompt(tok, z)) for j in (0, 1) for z in variants(q, j))
        if n > 2048:
            filtered.append(q["cf_id"])
            continue
        lengths.append(n)
        q["anchor"] = len(roster) % 2
        roster.append(q)
        qs.extend(variants(q, q["anchor"]))
    assert len(qs) == len({q["id"] for q in qs}) == 4 * len(roster)
    for q in roster:
        assert len({norm(x) for x, y in q["tests"]}) == 10
        assert len({norm(y) for x, y in q["tests"][:3]}) == 3
    prompts = [dict(id=q["id"], prompt=q["prompt"], examples=[]) for q in qs]
    for f, data in [("roster", roster), ("questions", qs), ("prompts", prompts)]:
        jsonl(DIR / (f + ".jsonl"), data)
    plan = dict(
        n=len(roster),
        requests=len(qs),
        max_prompt=max(lengths),
        filtered=filtered,
        rating=Counter(q["rating"] for q in roster),
        anchor=Counter(q["anchor"] for q in roster),
        files={
            f: sha(DIR / f)
            for f in ("census.json", "roster.jsonl", "questions.jsonl", "prompts.jsonl")
        },
        scripts={f: sha(HERE / f) for f in ("panel_ww.py", "exclusions.py")},
    )
    save(DIR / "panel.json", plan, freeze=True)
    print(plan)


if __name__ == "__main__":
    {"census": census, "freeze": freeze}[sys.argv[1]]()
