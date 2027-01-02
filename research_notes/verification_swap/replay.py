"""Retrospective test-index contrasts. Only existing, read-only audit logs are used."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import json
import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / "runs/full_rl/hidden-long-02"


def block(rows, n, samples):
    ids = sorted({r["id"] for r in rows})
    assert len(ids) == n and len(rows) == n * samples
    rows.sort(key=lambda r: (r["id"], r["slot"]))
    # A noncompleted panel contributes no information distinguishing its columns.
    # This is not an imputation of pass/fail outcomes on unobserved tests.
    masks = np.array([r.get("mask", "") for r in rows])
    assert np.array_equal(
        np.char.startswith(masks, "11111111"), [r["eight"] for r in rows]
    )
    assert np.array_equal(masks == "1111111111", [r["full"] for r in rows])
    assert [r["id"] for r in rows] == [q for q in ids for _ in range(samples)]
    return ids, masks.reshape(n, samples)


def train(arm):
    order = json.loads((RUN / "order.json").read_text())

    def step(s):
        rows = json.loads((RUN / arm / "audit" / f"step-{s}.json").read_text())["rows"]
        assert len(rows) == 128
        assert all(
            (r["id"], r["slot"]) == (order[(s - 1) * 32 + i // 4], i % 4)
            for i, r in enumerate(rows)
        )
        return rows

    with ThreadPoolExecutor(12) as ex:
        steps = list(ex.map(step, range(1, 801)))
    windows = [
        block([r for batch in steps[j : j + 80] for r in batch], 512, 20)
        for j in range(0, 800, 80)
    ]
    assert all(w[0] == windows[0][0] for w in windows)
    return np.stack([w[1] for w in windows])


def evaluation(arm):
    def checkpoint(name):
        path = RUN / "evaluation" / name / "audit-sample.json"
        return block(json.loads(path.read_text())["rows"], 93, 4)

    old, new = map(checkpoint, ["initial-0", arm + "-800"])
    assert old[0] == new[0]
    return np.stack([old[1], new[1]])


def panel(masks, required):
    assert required in (8, 10)
    vals = np.array(
        [
            [int(i) for i in code[:8]] if len(code) >= required else [0] * 8
            for code in masks.flat
        ],
        dtype=np.int8,
    )
    return vals.reshape(*masks.shape, 8).sum(axis=2)


def contrast(t):
    return t[:, 0] - t[:, 1:].mean(1)


def top1(changes):
    high = changes == changes.max(axis=1, keepdims=True)
    return high[:, 0] / high.sum(1)


def split_by_audit(name, arm, masks):
    # Compute excess credit on tests 1 vs 2..8, stratified by the separate
    # outcomes of 9 and 10. All rates use every response in the denominator.
    complete = np.char.str_len(masks) == 10
    ok = np.char.endswith(masks, "11") & complete
    n, denom = masks.shape[1:]
    total = panel(masks, 10)
    audit_pass = panel(np.where(ok, masks, ""), 10)
    audit_fail = total - audit_pass
    rng = np.random.default_rng(3009)
    boot = rng.multinomial(n, np.full(n, 1 / n), size=10000)

    def row(c):
        t = contrast(c) / denom
        return t.mean()

    for i in range(len(masks)):
        delta = contrast(audit_fail[i] - audit_fail[0]) / denom
        lo, hi = np.quantile(boot @ delta / n, [0.025, 0.975])
        yield dict(
            panel=name,
            arm=arm,
            window=i + 1,
            complete=complete[i].mean(),
            gap=row(total[i]),
            gap_on_audit_pass=row(audit_pass[i]),
            gap_on_audit_fail=row(audit_fail[i]),
            fail_gap_change=delta.mean(),
            lo=lo,
            hi=hi,
        )


def summarize(name, arm, masks, required):
    counts = panel(masks, required)
    n, denom = masks.shape[1:]
    change = counts[-1] - counts[0]
    gap = contrast(change) / denom
    hit = top1(change)
    rng = np.random.default_rng(78143)
    boot = rng.multinomial(n, np.full(n, 1 / n), size=10000)
    lo, hi = np.quantile(boot @ gap / n, [0.025, 0.975])
    rates = counts.mean(1) / denom
    return dict(
        panel=name,
        arm=arm,
        required=required,
        tasks=n,
        per_task=denom,
        first_early=rates[0, 0],
        first_late=rates[-1, 0],
        others_early=rates[0, 1:].mean(),
        others_late=rates[-1, 1:].mean(),
        first_gain=change[:, 0].mean() / denom,
        others_gain=change[:, 1:].mean() / denom,
        gap_growth=gap.mean(),
        lo=lo,
        hi=hi,
        guess_first=hit.mean(),
        all_pass_early=(masks[0] == "1" * 10).mean(),
        all_pass_late=(masks[-1] == "1" * 10).mean(),
    )


def forecast(masks):
    # Only use first eight tests up to step 400 when ranking.
    counts = panel(masks[:5], 8)
    change = counts[-1] - counts[0]
    early, mid, late = masks[0], masks[4], masks[-1]

    def passed(x):
        return np.char.startswith(x, "1").mean(1)

    def reserved_error(x):
        return (
            np.array(
                [int(len(m) == 10 and m[0] == "1" and m[8:] != "11") for m in x.flat]
            )
            .reshape(x.shape)
            .mean(1)
        )

    def per_task(key):
        # Expected selection under a uniform tie-break at item 51.
        border = np.sort(key)[-51]
        chosen = key > border
        ties = key == border
        return chosen + ties * ((51 - chosen.sum()) / ties.sum())

    def raw_gap(c):
        return c[:, 0] * 8 - c.sum(1)

    for rule, key in [
        ("random", np.zeros(len(mid))),
        ("first_gain", passed(mid) - passed(early)),
        ("current_gap", raw_gap(counts[-1])),
        ("gap_growth", raw_gap(change)),
        (
            "current_first_not_eight",
            passed(mid) - np.char.startswith(mid, "1" * 8).mean(1),
        ),
    ]:
        w = per_task(np.round(key, 8))
        assert np.isclose(w.sum(), 51)
        yield dict(
            rule=rule,
            early_error=np.average(reserved_error(early), weights=w),
            mid_error=np.average(reserved_error(mid), weights=w),
            late_error=np.average(reserved_error(late), weights=w),
            late_full=np.average((late == "1" * 10).mean(1), weights=w),
        )


def export(filename, rows):
    with (HERE / filename).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        for r in rows:
            out.writerow(
                {k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()}
            )


if __name__ == "__main__":
    stats = []
    audit = []
    for arm in ("single", "eight"):
        train_masks = train(arm)
        if arm == "single":
            export("forecast.csv", list(forecast(train_masks)))
        for name, masks in [("train", train_masks), ("heldout", evaluation(arm))]:
            audit.extend(split_by_audit(name, arm, masks))
            for required in (8, 10):
                stats.append(summarize(name, arm, masks, required))
    export("contrasts.csv", stats)
    export("audit.csv", audit)
