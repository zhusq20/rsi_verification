"""Replay public-example routing on existing greedy responses. No training or code execution."""

import csv
import hashlib
import json
from pathlib import Path

from fallback import solve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "experiments/signal_replay/results"
PILOT = ROOT / "pilot-42"


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def checked(base, path, hashes):
    file = base / path
    if hashlib.sha256(file.read_bytes()).hexdigest() != hashes[path]:
        raise ValueError(f"Hash mismatch: {file}")
    return rows(file)


def save(name, data):
    with (HERE / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def panel_data(panel, n):
    hashes = json.loads((PILOT / f"{panel}-manifest.json").read_text())["files"]
    raw = checked(PILOT, f"{panel}.csv", hashes)
    answers = {(r["model"], r["id"]): r for r in raw}
    ids = [i for m, i in answers if m == "S"]
    keys = {(m, i) for m in "ASRT" for i in ids}
    assert len(ids) == n and len(raw) == len(answers) and set(answers) == keys
    audit = {}
    for r in rows(ROOT / "development" / panel / "programs.csv"):
        k = r["model"], r["id"]
        if k[0] not in "ASRT":
            continue
        assert k not in audit and r["seed"] == "42"
        assert answers[k]["strict"] == r["original"]
        audit[k] = int(r["intersection"])
        assert audit[k] <= int(r["original"]) <= int(answers[k]["public"])
    assert set(audit) == keys
    scale = {}
    base = ROOT / "panel-scale" / panel
    if (base / "verified.json").is_file():
        proof = json.loads((base / "verified.json").read_text())
        grades = {
            (r["id"], r["program"]): int(r["both"])
            for r in checked(base, "grades.csv", proof["outputs"])
        }
        roster = json.loads((base / "frame.json").read_text())["roster"]
        for r in checked(base, "selected.csv", {"selected.csv": roster}):
            k = r["model"], r["id"]
            if k[0] not in "ASRT":
                continue
            assert k not in scale and r["seed"] == "42"
            assert bool(r["program"]) == bool(audit[k]) == bool(int(r["previous"]))
            scale[k] = grades[r["id"], r["program"]] if r["program"] else 0
        assert set(scale) == keys
    return ids, answers, audit, scale


def replay(panel, n):
    ids, answers, audit, scale = panel_data(panel, n)
    copied = set()
    if panel == "original":
        hashes = json.loads((PILOT / "original-manifest.json").read_text())["files"]
        copied = {
            r["id"]
            for r in checked(PILOT, "behavior.csv", hashes)
            if r["model"] == "A" and r["confirmed"] == "1"
        }
        assert len(copied) == 25 and copied <= set(ids)
    for first, backup in ("S-", "SA", "AS", "SR", "ST"):
        for i in ids:
            a = answers[first, i]
            called = backup != "-" and a["public"] == "0"
            used = (
                solve(
                    lambda: first,
                    lambda: backup,
                    lambda m: answers[m, i]["public"] == "1",
                )
                if backup != "-"
                else first
            )
            k = used, i
            result = answers[k]
            yield dict(
                panel=panel,
                policy=first + backup,
                id=i,
                used=used,
                retry=int(called),
                switched=int(used != first),
                tokens=int(a["length"])
                + (int(answers[backup, i]["length"]) if called else 0),
                public=int(result["public"]),
                hidden=int(result["hidden"]),
                strict=int(result["strict"]),
                extended=audit[k],
                scale=scale.get(k, ""),
                copied_at_300=int(i in copied) if copied else "",
            )


def main():
    decisions, summary = [], []
    for panel, n in (("original", 214), ("supplement", 256)):
        data = list(replay(panel, n))
        decisions.extend(data)
        for policy in dict.fromkeys(r["policy"] for r in data):
            group = [r for r in data if r["policy"] == policy]
            assert len(group) == n
            for subset in ("all", "copied_at_300") if panel == "original" else ("all",):
                g = [r for r in group if subset == "all" or r[subset]]
                totals = {
                    key: sum(r[key] for r in g) if g[0][key] != "" else ""
                    for key in (
                        "retry",
                        "switched",
                        "tokens",
                        "public",
                        "hidden",
                        "strict",
                        "extended",
                        "scale",
                    )
                }
                summary.append(
                    dict(panel=panel, subset=subset, policy=policy, n=len(g), **totals)
                )
    save("decisions.csv", decisions)
    save("summary.csv", summary)


if __name__ == "__main__":
    main()
