"""Read the frozen P2 evaluations only. No generated code is executed."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / "runs/full_rl"
P2 = RUN / "feedback-01"
OUT = RUN / "probe-mechanism-01"
STATES = ("stay", "trunk", "switch", "base", "base_on_stay")
SEEDS = (42, 137)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def folder(seed, state):
    return P2 / str(seed) / ("base" if state == "base" else "p2/" + state)


def questions():
    path = RUN / "hidden-long-02"
    hashes = json.loads((path / "settings.json").read_text())["hashes"]
    out = {}
    for split, n in [("train", 512), ("eval", 93)]:
        f = path / (split + ".jsonl")
        raw = f.read_bytes()
        assert digest(raw) == hashes[f.name]
        data = [json.loads(line) for line in raw.splitlines()]
        assert len(data) == n
        for r in data:
            assert r["id"] not in out
            out[r["id"]] = (split, r["prompt"])
    return out


def load(seed, state):
    info = json.loads((P2 / str(seed) / "assignment.json").read_text())
    qs = questions()
    src = "stay" if state == "base_on_stay" else state
    where = folder(seed, src) / "evaluation"
    rows = []
    for split in ("train", "eval"):
        seen = set()
        for f in sorted(where.glob(split + "-*.jsonl")):
            for line in f.read_text().splitlines():
                r = json.loads(line)
                q, m = r["id"], r["mask"]
                assert qs[q][0] == split and len(m) == 10 and set(m) <= set("10IET")
                key = q, r["slot"]
                assert key not in seen and 0 <= r["slot"] < 16
                seen.add(key)
                test = (
                    0
                    if split == "eval"
                    else info["paid"][q] ^ int(src == "switch" and q in info["switch"])
                )
                if m[test] == "1":
                    rows.append(
                        dict(
                            id=q,
                            slot=r["slot"],
                            split=split,
                            weak=test,
                            mask=m,
                            response=r["response"],
                            length=r["length"],
                            stopped=r["stopped"],
                        )
                    )
        assert len(seen) == 16 * sum(s == split for s, _ in qs.values())
    return sorted(rows, key=lambda r: (r["split"], r["id"], r["slot"]))


def signature(rows):
    return digest(json.dumps(rows, sort_keys=True).encode())
