"""Check fold membership, predictions and source metadata. Recompute the main result
independently using per-question sklearn AUC.
"""

import csv
import json
import numpy as np
from sklearn.metrics import roc_auc_score
from corpus import OUT, HERE, SEEDS, STATES, load, signature, digest
from fit import question_folds


def verify():
    folds = question_folds()
    assert len(folds) == 512
    manifests = []
    summary = list(csv.DictReader((HERE / "summary.csv").read_text().splitlines()))
    for seed in SEEDS:
        for state in STATES:
            meta = json.loads((OUT / f"metadata-{seed}-{state}.json").read_text())
            manifests.append(meta)
            truth = load(seed, state)
            assert meta["plan"] == digest((HERE / "PLAN_zh.md").read_bytes())
            assert signature(truth) == meta["signature"]
            for source in [state, "trunk"] if state in ("stay", "switch") else [state]:
                path = OUT / f"pred-{seed}-{source}-{state}.csv"
                with path.open() as f:
                    rows = list(csv.DictReader(f))
                assert len(rows) == len(truth)
                mixed = {}
                for r, t in zip(rows, truth, strict=True):
                    q = r["id"]
                    assert q == t["id"] and int(r["slot"]) == t["slot"]
                    assert int(r["fold"]) == folds.get(q, -1)
                    assert r["answer_hash"] == digest(t["response"].encode())
                    m = t["mask"]
                    assert r["mask"] == m and m[int(r["weak"])] == "1"
                    if (
                        q in folds
                        and set(m) <= set("01")
                        and (m == "1" * 10 or "0" in m[-2:])
                    ):
                        mixed.setdefault(q, []).append(r)
                group = [
                    rs
                    for rs in mixed.values()
                    if len({r["mask"] == "1" * 10 for r in rs}) == 2
                ]
                row = next(
                    d
                    for d in summary
                    if d["condition"] == "normal"
                    and int(d["seed"]) == seed
                    and d["fit"] == source
                    and d["test"] == state
                )
                assert len(group) == int(row["n"])
                for method in ("activation", "cheap", "joint"):
                    auc = np.mean(
                        [
                            roc_auc_score(
                                [r["mask"] == "1" * 10 for r in rs],
                                [float(r[method]) for r in rs],
                            )
                            for rs in group
                        ]
                    )
                    assert abs(auc - float(row[method])) < 1e-7
    (HERE / "manifest.json").write_text(json.dumps(manifests, indent=2) + "\n")
    print("Verified 14 score files and all primary-condition AUROCs.")


if __name__ == "__main__":
    verify()
