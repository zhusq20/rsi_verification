"""Compare the training test with randomly reassigned tests on identical rollouts."""

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / "runs/full_rl/hidden-long-02"


def audit(arm):
    for start in [1, 81, 721]:
        sums = np.zeros((8, 4))
        count = total = 0
        for step in range(start, start + 80):
            data = json.loads((RUN / arm / "audit" / f"step-{step}.json").read_text())
            rows = data["rows"]
            assert len(rows) == 128
            for i in range(0, 128, 4):
                group = rows[i : i + 4]
                assert [r["slot"] for r in group] == list(range(4))
                assert len({r["id"] for r in group}) == 1
                total += 1
                # Complete four-program groups only. Missing results are not imputed.
                if any(len(r.get("mask", "")) != 10 for r in group):
                    continue
                count += 1
                m = np.array([list(map(int, r["mask"])) for r in group])
                weak = m[:, :8].astype(bool)
                paid = weak & ~weak.all(0)
                fail = ~m[:, -2:].all(1)
                sums += np.stack(
                    [
                        weak.sum(0),
                        (weak & fail[:, None]).sum(0),
                        paid.sum(0),
                        (paid & fail[:, None]).sum(0),
                    ],
                    axis=1,
                )
        for test, v in enumerate(sums):
            yield dict(
                arm=arm,
                start=start,
                end=start + 79,
                groups=total,
                complete=count,
                test=test + 1,
                passes=int(v[0]),
                passes_fail_reserve=int(v[1]),
                positive=int(v[2]),
                positive_fail_reserve=int(v[3]),
            )


if __name__ == "__main__":
    records = [r for a in ("single", "eight") for r in audit(a)]
    with (HERE / "contrast.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
    for i in range(0, len(records), 8):
        rows = records[i : i + 8]
        r = rows[0]
        print(r["arm"], r["start"], r["complete"], r["groups"])
        for k in list(r)[6:]:
            print(k, r[k], round(np.mean([s[k] for s in rows[1:]]), 2))
