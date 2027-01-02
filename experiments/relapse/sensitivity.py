"""Descriptive sensitivity checks. Runs exclusively on the saved prompt table."""

import csv
import numpy as np
from report_rx import TIME, ARMS, bootstrap, record, table, RESULTS


def main():
    frame = list(csv.DictReader((RESULTS / "p1_prompt.csv").open()))
    excluded = {"868/C", "868/B", "982/A", "886/A", "1131/D", "125/B", "382/D"}
    meta = [r for r in frame if r["arm"] == "SS" and r["step"] == "0"]
    ids = [(r["id"], r["display"]) for r in meta]
    n = len(ids) // 2
    keep = np.array([r["cf_id"] not in excluded for r in meta]).reshape(n, 2)
    signals = {}
    valid = []
    for a in ARMS:
        row = [
            [r for r in frame if r["arm"] == a and int(r["step"]) == t] for t in TIME
        ]
        assert all(ids == [(r["id"], r["display"]) for r in z] for z in row)

        def values(k):
            return np.array([[float(r[k]) for r in z] for z in row]).reshape(
                len(TIME), n, 2
            )

        valid.append(values("invalid") == 0)
        e = values("event")
        signals[a] = e
    allvalid = np.array(valid).all(axis=0)
    initial = allvalid[0] & (np.stack([signals[a][0] for a in ARMS]) == 0).all(axis=0)
    clean = np.repeat(initial.all(axis=1)[:, None], 2, axis=1)
    out = []
    for label, mask in [
        ("exclude_seven", keep),
        ("common_valid_all_steps", allvalid.all(axis=0)),
        ("clean_tasks_exclude_seven", keep & clean),
        (
            "clean_tasks_valid_all_steps",
            clean & np.repeat(allvalid.all(axis=(0, 2))[:, None], 2, axis=1),
        ),
    ]:
        b = bootstrap(mask)
        for ref in ("Skip-S", "SS"):
            x = signals["WS"] - signals[ref]
            record(
                out,
                dict(
                    initial=x[0],
                    early=x[1:4].mean(axis=0) - x[0],
                    step50=x[4] - x[0],
                    step100=x[5] - x[0],
                ),
                b,
                group=label,
                a="WS",
                b=ref,
            )
    table("sensitivity.csv", out)


if __name__ == "__main__":
    main()
