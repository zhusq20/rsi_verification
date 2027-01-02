"""Check provenance and agreement between linear predictions and observed updates."""

import json
import math
import sys
from statistics import mean
from data import OUT, save, sha, ckpt, N
from samples import build


def validate(m):
    d = OUT / m
    pool, data, pairs = build(m)
    assert len(data) == len(pool) * N
    assert all(
        len({tuple(a.split()) for a, b in q["tests"]}) == len(q["tests"])
        for q in pool.values()
    )
    assert all("Example\n" not in q["body"] for q in pool.values())
    scale = json.loads((d / "scale.json").read_text())
    src = [
        r for i in range(8) for r in json.loads((d / f"source-{i}.json").read_text())
    ]
    targets = [
        r for i in range(8) for r in json.loads((d / f"target-{i}.json").read_text())
    ]
    unique = {(p["id"], p["label"]): p for p in pairs}
    assert len(unique) == len(src) + len(targets) == len(pairs)
    for record in src + targets:
        p = unique.pop((record["id"], record["label"]))
        assert all(record[k] == v for k, v in p.items())
        assert data[p["id"], p["neg"]]["label"] == "rejected"
        assert data[p["id"], p["pos"]]["label"] == p["label"]
        assert record["norm"] > 0 and math.isfinite(record["base"])
    assert not unique
    checks = []
    for r in targets:
        for k, x in r["mean_cos"].items():
            assert abs(x) <= scale["norms"][k] + 1e-5
            pred = x * r["norm"] * scale["step"] / scale["norms"][k]
            actual = r["delta"][k]
            checks.append((pred, actual))
    a, b = zip(*checks)

    def norm(v):
        return math.sqrt(sum(s * s for s in v))

    agreement = sum(x * y for x, y in checks) / (norm(a) * norm(b))
    sign = mean(int(x * y > 0) for x, y in checks)
    report = dict(
        pairs=len(pairs),
        training=len(src),
        heldout=len(targets),
        contrasts=len(a),
        directional_agreement=agreement,
        sign_agreement=sign,
    )
    print(report, flush=True)
    save(d / "verified.json", report)


if __name__ == "__main__":
    assert sha(ckpt()) == json.loads((OUT / "plan.json").read_text())["checkpoint"]
    for m in sys.argv[1:]:
        validate(m)
