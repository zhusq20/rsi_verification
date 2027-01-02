"""Small shared readers used by the isolated arithmetic audit."""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
ROOT = BASE / "results"
PILOT = ROOT / "pilot-42"
EARLY = BASE.parent / "p0_codecontests/bd_replications"


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def obj(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def total(data, k):
    return sum(int(r[k]) for r in data)


def matches(a, b):
    assert math.isclose(float(a), float(b), abs_tol=1e-9), (a, b)


def group(data, k):
    z = defaultdict(list)
    for r in data:
        z[r[k]].append(r)
    return z


def line_items(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def fixed_inputs(path):
    meta = obj(path / "frozen.json")
    data = line_items(path / "cases.jsonl")
    assert (
        sha(path / "cases.jsonl") == meta["cases"]
        and sha(path / "methods.csv") == meta["methods"]
    )
    assert len(data) == meta.get("n", meta.get("tests"))
    counts = Counter(r["id"] for r in data)
    assert len({(r["id"], r["input"].rstrip("\r\n")) for r in data}) == len(data)
    assert len(rows(path / "methods.csv")) == meta["tasks"]
    for r in rows(path / "methods.csv"):
        assert counts[r["id"]] == int(r.get("n", r.get("added")))
    return counts


def prompt(r):
    return r["id"], int(r["show"])


def validated_csv(root, filename="scores"):
    path = root / (filename + ".csv")
    assert sha(path) == obj(path.with_suffix(".json"))["file"]
    return rows(path)
