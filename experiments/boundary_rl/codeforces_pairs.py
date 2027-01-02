"""Build nested training sets using only Open R1 Codeforces train, official_tests."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
import re

import pyarrow.parquet as pq

from pairs import ARMS, BATCH, DRAWS, LR, SEEDS, save, sha

REVISION = "fbe3f6e903ee854eec2e69e9d96d0306cde59baf"
COLUMNS = """id aliases title description rating input_format output_format
interaction_format tags official_tests generated_checker executable input_mode""".split()
# Ambiguous first field, special formats, multiple cases or inconsistent lower bound.
EXCLUDE = {"569/A", "611/A", "328/B", "349/B"}
SEED = 1225


def questions(folder):
    for line in Path(__file__).with_name("codeforces.sha256").read_text().splitlines():
        expected, name = line.split()
        path = folder / name
        assert sha(path) == expected, path
        for batch in pq.ParquetFile(path).iter_batches(64, columns=COLUMNS):
            for q in batch.to_pylist():
                if (
                    q["input_mode"] == "stdio"
                    and q["executable"]
                    and not q["generated_checker"]
                    and not q["interaction_format"]
                    and q["rating"]
                    and q["rating"] <= 1800
                    and q["id"] not in EXCLUDE
                    and "interactive" not in (q["tags"] or [])
                    and all(
                        q[k]
                        for k in (
                            "input_format",
                            "output_format",
                            "description",
                            "official_tests",
                        )
                    )
                ):
                    yield q


def bounds(s):
    c = (
        re.sub(r"\\leq?|≦", "≤", s.replace("$", ""))
        .replace("\\,", "")
        .replace("\\cdot", "·")
    )
    c = re.sub(r"\s+", " ", c.replace(" ", "").replace("{", "").replace("}", ""))
    m = re.search(
        r"(?<![0-9−–-])\b([012]) *≤ *([a-zA-Z])(?: *, *[a-zA-Z])* *≤ *([0-9]+(?: [0-9]+)*)",
        c[:220],
    )
    if (
        not m
        or "≤" in c[: m.start()]
        or re.search(r"\b(test|tests|cases|queries)\b", c[: m.start()], re.I)
    ):
        return
    # The bound must be on the first variable declared in the input format.
    names = re.findall(
        r"\b[a-zA-Z]\b", c[: m.start()].replace(" a ", " ").removeprefix("A ")
    )
    if not names or names[0] != m[2]:
        return
    # For 10^k and a * 10^k only need to certify regular inputs <= 50.
    cap = int(m[3].replace(" ", ""))
    tail = c[m.end() :].lstrip()
    if re.match(r"^(?:· *10 *)?\^ *[2-9]", tail) or re.match(r"^· *10[2-9]", tail):
        cap = 51
    return m[2], int(m[1]), min(cap, 51)


def pair(q):
    s, out = q["input_format"], q["output_format"]
    body = (
        q["description"].strip()
        + "\n\nInput\n\n"
        + s.strip()
        + "\n\nOutput\n\n"
        + out.strip()
    )
    if (
        re.search(
            r"test\s*case|multiple tests|each test|number of tests|several tests|each query|for each|absolute|relative|interactive|any of|any one|any answer",
            s + " " + out,
            re.I,
        )
        or re.search(
            r"http|<img|<image|\.png|\.jpg|[а-яА-Я]|\b(picture|figure|image|illustration|samples?|examples?)\b",
            body,
            re.I,
        )
        or not re.search(
            r"\b(integer|number|value|answer|result|minimum|maximum)\b", out, re.I
        )
    ):
        return
    bound = bounds(s)
    if not bound:
        return
    var, lower, cap = bound
    seen = {}
    for i, t in enumerate(q["official_tests"]):
        x = (t["input"] or "").replace("\r\n", "\n").strip()
        y = (t["output"] or "").strip()
        key = tuple(x.split())
        if (
            not key
            or not re.fullmatch("[0-9]{1,19}", key[0])
            or not re.fullmatch("-?[0-9]+", y)
            or int(key[0]) < lower
        ):
            return
        if seen.setdefault(key, (i, int(key[0]), x, y))[-1] != y:
            return
    if len(seen) < 4:
        return
    tests = list(seen.values())
    a = next((t for t in tests if lower + 2 <= t[1] < cap), None)
    b = next((t for t in tests if t[1] == lower), None)
    if not a or not b:
        return
    use = [a, b] + [t for t in tests if t != a and t != b][:2]
    return dict(
        id="cf-" + q["id"].replace("/", "-"),
        source="open-r1/codeforces",
        cf_id=q["id"],
        title=q["title"],
        rating=q["rating"],
        prompt=body,
        variable=var,
        lower=lower,
        regular_cap_exclusive=cap,
        indices=[t[0] for t in use],
        tests=[[t[2], t[3]] for t in use],
    )


def shingles(text):
    words = re.findall("[a-z]+", text.lower())
    return {tuple(words[i : i + 7]) for i in range(len(words) - 6)}


def unique(candidates):
    index = defaultdict(list)
    lengths = []

    def add(grams):
        for g in grams:
            index[g].append(len(lengths))
        lengths.append(len(grams))

    # Only compare statement fingerprints. Never take old inputs or labels.
    for suffix in ("", "_train"):
        for r in json.loads(
            Path(f"data/upstream/cure/CodeContests{suffix}.json").read_bytes()
        ):
            add(shingles(r["question"].partition("Examples")[0]))
    names = set()
    ids = set()
    for q, r in candidates:
        grams = shingles(q["description"])
        hits = Counter(i for g in grams for i in index[g])
        title = re.sub(
            r"\W+",
            "",
            re.sub(r"\s*\([^()]*(?:version|edition)[^()]*\)$", "", q["title"].lower()),
        )
        aliases = {q["id"], *(q["aliases"] or [])}
        if (
            len(grams) < 10
            or title in names
            or ids & aliases
            or any(n >= 0.45 * min(len(grams), lengths[i]) for i, n in hits.items())
        ):
            continue
        names.add(title)
        ids.update(aliases)
        add(grams)
        yield r


def build(folder):
    pool = [(q, r) for q in questions(folder) if (r := pair(q))]
    rng = random.Random(SEED)
    rng.shuffle(pool)
    pool.sort(key=lambda x: x[1]["rating"])
    rows = list(unique(pool))
    print(
        "Eligible",
        len(pool),
        "after deduplication",
        len(rows),
        Counter(r["rating"] for r in rows),
    )
    assert len(rows) >= 500

    # Systematic sampling across the most frequent boundary answers and ratings.
    # Shuffle ties above. Never use model results or change the chosen test pair.
    def strata(r):
        answer = r["tests"][1][1]
        return (answer if answer in ("0", "1") else "other", r["rating"], r["lower"])

    ranked = sorted(rows[:500], key=strata)
    offset = rng.randrange(5)
    test = ranked[offset::5]
    train = [r for i, r in enumerate(ranked) if i % 5 != offset]
    offset = rng.randrange(20)
    small = [r for i, r in enumerate(train) if (i * 3 + offset) % 20 < 3]
    for part in (train, small, test):
        rng.shuffle(part)
    return train, small, test


def freeze(dest, train, small, test):
    dest.mkdir(parents=True, exist_ok=False)
    ids = {r["id"] for r in small}
    with (dest / "manifest.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "split",
                "in_small",
                "cf_id",
                "rating",
                "variable",
                "lower",
                "regular",
                "regular_idx",
                "boundary_idx",
                "other_1",
                "other_2",
            ]
        )
        for r in train + test:
            writer.writerow(
                [
                    "train" if r in train else "eval",
                    int(r["id"] in ids),
                    r["cf_id"],
                    r["rating"],
                    r["variable"],
                    r["lower"],
                    r["tests"][0][0].split()[0],
                    *r["indices"],
                ]
            )
    for rows in (train, small):
        root = dest / str(len(rows))
        root.mkdir()
        save(root / "train.json", rows)
        save(root / "eval.json", test)
        save(
            root / "plan.json",
            dict(
                source="open-r1/codeforces",
                revision=REVISION,
                split="train",
                case_source="official_tests",
                split_seed=SEED,
                hashes={s: sha(root / f"{s}.json") for s in ("train", "eval")},
                seeds=SEEDS,
                arms=ARMS,
                lr=LR,
                epochs=400 * BATCH // len(rows),
                steps=400,
                batch=BATCH,
                draws=DRAWS,
                answers=4,
                model="Qwen3-1.7B",
                temperature=0.75,
                limit=2048,
                primary="eval (regular pass - boundary pass) in regular arm minus boundary arm",
                secondary="both pass, all four selected cases pass, training gap",
            ),
        )
        print(root, Counter(r["rating"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    freeze(args.dest, *build(args.source))
