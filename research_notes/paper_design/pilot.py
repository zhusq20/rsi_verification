"""Descriptive decomposition of hidden-long-02 and a feedback signal ceiling."""

import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "runs/full_rl/hidden-long-02"


def save(name, rows):
    with (HERE / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def decomposition(arm):
    order = json.loads((BASE / "order.json").read_text())
    for t in range(0, 800, 80):
        groups = []
        for s in range(t + 1, t + 81):
            rows = json.loads((BASE / arm / "audit" / f"step-{s}.json").read_text())[
                "rows"
            ]
            assert len(rows) == 128
            assert [(r["id"], r["slot"]) for r in rows] == [
                (order[32 * (s - 1) + j // 4], j % 4) for j in range(128)
            ]
            groups.extend([rows[i : i + 4] for i in range(0, 128, 4)])
        ids, counts = np.unique([g[0]["id"] for g in groups], return_counts=True)
        assert len(ids) == 512 and np.all(counts == 5)
        m = np.array([r.get("mask", "") for g in groups for r in g])
        complete = np.char.str_len(m) == 10
        a = np.char.startswith(m, "1")
        fail = complete & ~np.char.endswith(m, "11")
        # All seven comparisons carry equal weight per code sample. Incomplete
        # programs contribute no signed contrast, with no imputation of outcomes.
        others = np.array([mask[1:8].count("1") for mask in m])
        forward = int((7 - others)[fail & a].sum())
        reverse = int(others[fail & ~a].sum())
        shared = int(others[fail & a].sum())
        trials = 7 * len(m)
        assert (forward + shared) == 7 * sum(fail & a)
        weak = a.reshape(-1, 4).sum(1)
        # A random partition of four samples into two pairs, then averaging
        # the two signed unit-or-shorter vectors, has mass <= w(4-w)/6 in
        # expectation over the pairing, where w is number of positive rewards.
        active = ((weak > 0) & (weak < 4)).reshape(-1, 32).sum(1)
        yield dict(
            arm=arm,
            start=t + 1,
            end=t + 80,
            programs=len(m),
            complete=int(complete.sum()),
            strict=int((m == "1111111111").sum()),
            comparisons=trials,
            first_only=forward,
            other_only=reverse,
            both=shared,
            D=(forward + reverse) / trials,
            alignment=forward / (forward + reverse),
            R=(forward - reverse) / trials,
            first_audit_miss=(shared + forward) / trials,
            single_active_per_step=active.mean(),
            pair_mass_per_step=(weak * (4 - weak) / 6).sum() / 80,
        )


def ceiling(rows):
    # For T visits, uniform per-visit cap b/T, rank k. First-test trajectory only.
    for n in [32, 128, 512]:
        for k in [1, 4, 16]:
            for b in [0.0025, 0.01, 0.04, 1.0]:
                mass = np.mean([r["pair_mass_per_step"] for r in rows]) * n / 32
                yield dict(
                    batch=n,
                    rank=k,
                    b=b,
                    visits=50,
                    expected_mass=mass,
                    mean_snr_upper=mass * np.sqrt(b / (50 * k)),
                )


if __name__ == "__main__":
    rows = [r for a in ("single", "eight") for r in decomposition(a)]
    with (HERE.parent / "verification_swap" / "audit.csv").open() as f:
        ref = [r for r in csv.DictReader(f) if r["panel"] == "train"]
    assert len(ref) == len(rows)
    for r, s in zip(rows, ref):
        assert r["arm"] == s["arm"] and r["end"] == 80 * int(s["window"])
        assert abs(r["R"] - float(s["gap_on_audit_fail"])) < 1e-6
        assert np.isclose(r["R"], r["D"] * (2 * r["alignment"] - 1))
    save("pilot.csv", rows)
    save("ceiling.csv", list(ceiling(rows[:10])))
    for i in [0, 1, 9, 10, 19]:
        print(rows[i])
