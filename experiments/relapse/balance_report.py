"""Fresh stochastic audit: paired estimates for frozen baseline strata."""

import numpy as np
from holdout_rx import EXTRA, REPS, RUNS, STREAM_OFFSET, data
from selection import read, records, sha
from report_rx import p1_metrics, record, bootstrap, table, roster


def compare():
    frozen = records(EXTRA / "selected.jsonl")
    ids = [x["id"] for x in frozen]
    assert ids == [q["id"] for q in data(False)]
    full = [q["id"] + "-" + str(j) for q in roster("p1") for j in (0, 1)]
    pos = np.array([full.index(k) for k in ids])
    raw = {}
    export = []
    for arm in RUNS:
        root = EXTRA / arm
        assert read(root / "summary.json")["digest"] == sha(root / "results.jsonl")
        assert read(root / "identity.json")["plan"] == sha(EXTRA / "plan.json")
        rows = records(root / "results.jsonl")
        assert len(rows) == len(pos) * REPS
        for i, r in enumerate(rows):
            assert (
                r["id"] == ids[i // 8]
                and r["seed"] == 742600000 + 8 * STREAM_OFFSET + i
            )
        values = [p1_metrics(r) for r in rows]
        raw[arm] = {}
        for k in values[0]:
            z = np.zeros(len(full))
            z[pos] = np.array([v[k] for v in values]).reshape(-1, REPS).mean(1)
            raw[arm][k] = z.reshape(-1, 2)
    rates = []
    diff = []
    for group in ["no_higher", "lower", "equal", "zero8", "all_clean"]:
        m = np.zeros(len(full), bool)
        m[pos] = [q.get(group, group == "all_clean") for q in frozen]
        b = bootstrap(m.reshape(-1, 2))
        stats = {}
        for a in ("WS", "Skip-S"):
            metrics = {}
            for k, x in raw[a].items():
                y = raw[a + "@20"][k]
                metrics[k + "_0"] = x
                metrics[k + "_20"] = y
                metrics[k + "_change"] = y - x
            stats[a] = metrics
            record(rates, metrics, b, group=group, arm=a)
        record(
            diff,
            {k: stats["WS"][k] - stats["Skip-S"][k] for k in stats["WS"]},
            b,
            group=group,
            a="WS",
            b="Skip-S",
        )
    for j, q in enumerate(frozen):
        export.append(
            dict(
                id=q["id"],
                no_higher=q["no_higher"],
                zero8=q["zero8"],
                equal=q["equal"],
                **{a: raw[a]["event"].ravel()[pos[j]] for a in RUNS},
            )
        )
    table("balance_prompt.csv", export)
    table("balance_rates.csv", rates)
    table("balance_contrasts.csv", diff)
    for r in diff:
        if r["metric"] in ("event_0", "event_20", "event_change"):
            print(*r.values())


if __name__ == "__main__":
    compare()
