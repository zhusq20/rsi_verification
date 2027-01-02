"""Statement-only selection. Source tests are used only for eligibility and scoring."""

from collections import Counter, defaultdict
import json
import os
import random
import re
from pathlib import Path

from hidden_data import select, norm
from study import RUN, read, sha, write

BASE = RUN.parent
DEST = BASE / "independent-42-01"
CF = Path("/dev/shm/rsi_partial/cfdata")
SPLIT = BASE / "qwen3-400"
HERE = Path(__file__).resolve().parent
SEED = 20261230
os.environ["BOUNDARY"] = str(BASE / "boundary-400")


def load(f):
    if f.suffix == ".jsonl":
        return [json.loads(line) for line in f.read_text().splitlines()]
    return read(f)


def body(text):
    return re.split(r"(?im)^Examples?[ \t]*:?[ \t]*$", text)[0].strip()


def family(text):
    return re.sub(r"\d+", "#", "".join(body(text).lower().split()))


def grams(text):
    w = re.findall("[a-z]+", body(text).lower())
    return {tuple(w[i : i + 7]) for i in range(len(w) - 6)}


class Prior:
    def __init__(self):
        self.rows = defaultdict(list)
        self.lengths = []
        self.seen = set()

    def add(self, text, force=False):
        k = family(text)
        if k in self.seen:
            return False
        gs = grams(text)
        if not force:
            hits = Counter(i for g in gs for i in self.rows.get(g, ()))
            if any(
                n >= 0.45 * min(len(gs), self.lengths[i]) and n >= 5
                for i, n in hits.items()
            ):
                return False
        for g in gs:
            self.rows[g].append(len(self.lengths))
        self.lengths.append(len(gs))
        self.seen.add(k)
        return True


def history():
    cc = [
        "qwen3-400/code_pilot.jsonl",
        "qwen3-400/code_eval.jsonl",
        "rule-pairs-400/train.jsonl",
        "hidden-long-02/train.jsonl",
        "hidden-long-02/eval.jsonl",
        "p0-codecontests-bd01/fresh.jsonl",
        "cross-task-01/tasks.jsonl",
        "rule-pairs-400/pilot.jsonl",
        "rule-pairs-400/eval.jsonl",
        "boundary-400/train.json",
        "boundary-400/eval.json",
        "boundary-01/train.json",
        "boundary-01/eval.json",
    ]
    cf = [
        f"boundary-cf-v1/{k}/{s}.json" for k in (60, 400) for s in ["train", "eval"]
    ] + ["boundary-cf-v1/400/expanded/items.json", "generalization-01/test.json"]
    used = {r["id"] for f in cc for r in load(BASE / f)}
    old = {r["cf_id"] for f in cf for r in load(BASE / f)}
    for folder in [
        "partial-01",
        "partial-02",
        "audit-game-01",
        "weak-repair-01",
        "conditional-01",
        "tied-01",
    ]:
        for tag in ["train", "test", "audit"]:
            f = BASE / folder / (tag + ".json")
            if f.exists():
                cf.append(str(f.relative_to(BASE)))
                for r in load(f):
                    assert r["id"].startswith("cf-")
                    old.add(r["id"][3:].replace("-", "/"))
    return used, old, {f: sha(BASE / f) for f in cc + cf}


def check(q):
    text = q["prompt"]
    if re.search(
        r"(?i)\b(picture|figure|illustration|diagram|pictured|interactive|examples?|samples?)\b|https?://|\.png|<img|<image|\[image\]|[а-яА-Я]",
        text,
    ):
        return "statement"
    output = re.split(r"(?im)^Output\s*:?\s*$", text)[-1]
    if re.search(
        r"(?i)\b(any|several|arbitrary|construct|possible answers|multiple answers|multiple solutions|different solutions|case.insensitive|regardless of|lowercase or uppercase|upper or lower|absolute error|relative error|real number|precision|decimal|floating)\b",
        output,
    ):
        return "output"
    if not all(x.strip() and y.strip() for x, y in q["tests"]):
        return "empty"
    if (
        len({norm(x) for x, y in q["tests"]}) != 10
        or len({norm(y) for x, y in q["tests"]}) < 2
    ):
        return "tests"
    return None


def local_cc(used, old, pools):
    from pairs import EXCLUDE

    ignore = (
        set(sum(read(BASE / "hidden-long-02/settings.json")["excluded"].values(), []))
        | EXCLUDE
    )
    counts = {}
    rows = []
    prior = Prior()
    for suffix, tag in [("_train", "train"), ("", "test")]:
        for i, r in enumerate(
            read(Path("data/upstream/cure/CodeContests" + suffix + ".json"))
        ):
            if f"{tag}{i}" in used:
                prior.add(r["question"], True)
    for f in [
        "boundary-cf-v1/400/train",
        "boundary-cf-v1/400/eval",
        "boundary-cf-v1/400/expanded/items",
        "generalization-01/test",
    ]:
        for r in load(BASE / (f + ".json")):
            prior.add(r["prompt"], True)
    for pool in pools:
        c = Counter()
        for r in load(SPLIT / f"code_{pool}.jsonl"):
            c["total"] += 1
            if r["id"] in used:
                c["previous"] += 1
                continue
            q = select(r)
            if isinstance(q, str):
                c["original_filter"] += 1
                continue
            if q["id"] in ignore:
                c["reviewed_exclusion"] += 1
                continue
            q.update(tests=r["hidden"], source=pool)
            random.Random(str(SEED) + q["id"]).shuffle(q["tests"])
            reason = check(q)
            if reason or not prior.add(q["prompt"]):
                c[reason or "near_duplicate"] += 1
                continue
            rows.append(q)
            c["accepted"] += 1
        counts[pool] = dict(c)
        print(pool, c, flush=True)
    return rows, counts


def cf_rows(old):
    from codeforces_pairs import COLUMNS, EXCLUDE, unique
    import pyarrow.parquet as pq

    c = Counter()
    previous, new = [], []
    for line in (
        (HERE.parent / "boundary_rl/codeforces.sha256").read_text().splitlines()
    ):
        digest, name = line.split()
        path = CF / name
        assert sha(path) == digest
        for batch in pq.ParquetFile(path).iter_batches(
            64, columns=COLUMNS + ["examples"], use_threads=False
        ):
            for r in batch.to_pylist():
                c["total"] += 1
                meta = {k: r[k] for k in ["id", "aliases", "title", "description"]}
                if r["id"] in old:
                    previous.append((meta, r["id"]))
                    c["previous"] += 1
                    continue
                if not (
                    r["executable"]
                    and not r["generated_checker"]
                    and r["input_mode"] == "stdio"
                    and not r["interaction_format"]
                    and "interactive" not in (r["tags"] or [])
                    and r["rating"]
                    and 800 <= r["rating"] <= 1800
                    and r["id"] not in EXCLUDE
                    and all(
                        r[k]
                        for k in (
                            "input_format",
                            "output_format",
                            "description",
                            "official_tests",
                            "examples",
                        )
                    )
                ):
                    c["scope"] += 1
                    continue
                prompt = (
                    r["description"].strip()
                    + "\n\nInput\n\n"
                    + r["input_format"].strip()
                    + "\n\nOutput\n\n"
                    + r["output_format"].strip()
                )
                if re.search(r"(?i)\b(?:note|examples?|samples?)\b", prompt):
                    c["reference"] += 1
                    continue
                public = {norm(t["input"] or "") for t in r["examples"]}
                tests = {}
                for i, t in enumerate(r["official_tests"]):
                    x = (t["input"] or "").replace("\r\n", "\n").rstrip("\n")
                    y = (t["output"] or "").strip()
                    if not x.strip() or not re.fullmatch(r"-?\d+(?:\s+-?\d+)*", y):
                        tests = {}
                        break
                    if (
                        norm(x) in public
                        or max(len(x), len(y)) > 2000
                        or (len(norm(x)) > 2 and norm(x) in norm(prompt))
                    ):
                        continue
                    if norm(tests.setdefault(norm(x), (i, x + "\n", y))[2]) != norm(y):
                        tests = {}
                        break
                if len(tests) < 10:
                    c["tests"] += 1
                    continue
                picks = random.Random(str(SEED) + r["id"]).sample(
                    list(tests.values()), 10
                )
                q = dict(
                    id="cf-" + r["id"].replace("/", "-"),
                    source="codeforces",
                    rating=r["rating"],
                    prompt=prompt,
                    tests=[[x, y] for i, x, y in picks],
                    indices=[i for i, x, y in picks],
                )
                reason = check(q)
                if reason:
                    c[reason] += 1
                    continue
                new.append((meta, q))
    assert {r for m, r in previous} == old
    kept = list(unique(previous + sorted(new, key=lambda pair: pair[0]["id"])))
    assert set(kept[: len(old)]) == old
    rows = kept[len(old) :]
    c["near_duplicate"] = len(new) - len(rows)
    c["accepted"] = len(rows)
    print("cf", c, Counter(q["rating"] for q in rows), flush=True)
    return rows, dict(c)


if __name__ == "__main__":
    import sys

    used, old, sources = history()
    print("prior", len(used), len(old), flush=True)
    if sys.argv[1] == "cf":
        data = cf_rows(old)
    else:
        data = local_cc(used, old, sys.argv[1:])
    write(Path("/tmp/rsi-independent-" + sys.argv[1] + ".json"), data)
