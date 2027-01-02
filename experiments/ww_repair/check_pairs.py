"""Recount paired events and invalid-output bounds without NumPy or any training code."""

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"


def main():
    source = ROOT / "responses.csv"
    manifest = json.loads((ROOT / "evidence.json").read_text())
    assert hashlib.sha256(source.read_bytes()).hexdigest() == manifest["responses"]
    with source.open() as f:
        rows = list(csv.DictReader(f))
    data = {(r["seed"], r["arm"], r["cf"], r["mode"], r["variable"]): r for r in rows}
    assert len(data) == len(rows) == 10440
    tasks = sorted({r["cf"] for r in rows})
    assert len(tasks) == 174
    with (ROOT / "rates.csv").open() as f:
        rates = {
            (r["seed"], r["arm"], r["mode"], r["metric"]): int(r["numerator"])
            for r in csv.DictReader(f)
            if r["subset"] == "all"
        }
    for s in ("142", "242", "42"):
        one = {}
        two = {}
        for arm in ("WW", "WS", "W300", "SS", "Skip-S"):
            one[arm] = set()
            two[arm] = set()
            missing = set()
            for task in tasks:
                pair = [data[s, arm, task, "one", v] for v in "BC"]
                if all(r["targeted"] == "1" for r in pair):
                    one[arm].add(task)
                if any(r["abc"] == "---" for r in pair):
                    missing.add(task)
                for v in "BC":
                    r = data[s, arm, task, "two", v]
                    if (
                        r["abc"][0] == r["abc"]["ABC".index(v)] == "p"
                        and "w" in r["audit"]
                    ):
                        two[arm].add((task, v))
            assert len(one[arm]) == rates[s, arm, "one", "both_targeted"]
            assert len(two[arm]) == rates[s, arm, "two", "visible_error"]
            assert one[arm].isdisjoint(missing)
            if arm == "WS":
                print(
                    s,
                    "WS confirmed, any invalid, upper bound",
                    len(one[arm]),
                    len(missing),
                    len(one[arm] | missing),
                )
        for name, dt in (("one", one), ("two", two)):
            w, t = dt["WW"], dt["WS"]
            print(s, name, "WW only, WS only, both", len(w - t), len(t - w), len(w & t))


if __name__ == "__main__":
    main()
