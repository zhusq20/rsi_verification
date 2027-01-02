"""Offline, exploratory grouping of hidden-long-02. No candidate execution."""

import csv
from pathlib import Path
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / "runs/full_rl/hidden-long-02"


def train(arm):
    order = json.loads((RUN / "order.json").read_text())

    def step(s):
        rows = json.loads((RUN / arm / "audit" / f"step-{s}.json").read_text())["rows"]
        assert len(rows) == 128
        assert [(r["id"], r["slot"]) for r in rows] == [
            (order[(s - 1) * 32 + i // 4], i % 4) for i in range(128)
        ]
        for j in range(0, 128, 4):
            group = rows[j : j + 4]
            if arm == "single":
                assert all(r["consistent"] for r in group)
                for r in group:
                    assert (r["adv"] > 0) == (
                        r["weak"] and not all(x["weak"] for x in group)
                    )
        return [r.get("mask", "") for r in rows]

    with ThreadPoolExecutor(12) as pool:
        masks = np.asarray(list(pool.map(step, range(1, 801)))).reshape(50, 512, 4)
    tasks = np.array(order).reshape(50, 512)
    assert all(set(row) == set(tasks[0]) for row in tasks) and len(set(tasks[0])) == 512
    sorted_by_task = np.take_along_axis(masks, tasks.argsort(1)[:, :, None], axis=1)
    return (
        sorted_by_task.reshape(10, 5, 512, 4).transpose(0, 2, 1, 3).reshape(10, 512, 20)
    )


def write(name, rows):
    with (HERE / name).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def first(hits):
    # Hits are indexed by revisit, then task. Use the final index for no event.
    return np.where(hits.any(0), hits.argmax(0), len(hits))


def positives(reward):
    return reward & ~reward.all(axis=-1, keepdims=True)


def main():
    # The two logs share the same task set and visit order. train() verifies
    # IDs and slots and returns each task's visits in chronological order.
    assert (RUN / "single/audit/complete").exists() and (
        RUN / "eight/audit/complete"
    ).exists()
    single = train("single")
    eight = train("eight")
    assert single.shape == eight.shape == (10, 512, 20)
    m = single[1:].transpose(1, 0, 2).reshape(512, 45, 4).transpose(1, 0, 2)
    w = np.char.startswith(m, "1")
    strong = np.char.startswith(m, "1" * 8)
    full = m == "1" * 10
    err = w & ~full
    pos = positives(w)
    bad = err & pos
    good = full & pos
    assert (bad.sum(), good.sum()) == (5653, 2702)
    fbad = first(bad.any(2))
    fgood = first(full.any(2))
    complete = np.char.str_len(m) == 10
    audit_fail = w & complete & ~np.char.endswith(m, "11")
    summaries, windows, controls = [], [], []
    for source, base in [("eight", eight), ("single", single)]:
        for depth in (8, 10):
            k = np.char.startswith(base[0], "1" * depth).sum(1)
            j = np.char.startswith(base[0], "1").sum(1)
            groups = {
                "zero_no_pass": (k == 0) & (j == 0),
                "zero_with_pass": (k == 0) & (j > 0),
                "1-4": (k >= 1) & (k <= 4),
                "5-9": (k >= 5) & (k <= 9),
                "10-20": k >= 10,
            }
            assert np.all(np.stack(list(groups.values())).sum(0) == 1)
            for label, b in groups.items():
                common = dict(
                    calibration=source, tests=depth, group=label, tasks=b.sum()
                )
                summaries.append(
                    dict(
                        **common,
                        wrong_first=(fbad[b] < fgood[b]).sum(),
                        correct_first=(fgood[b] < fbad[b]).sum(),
                        same_visit=((fbad[b] == fgood[b]) & (fbad[b] < 45)).sum(),
                        neither=((fbad[b] == 45) & (fgood[b] == 45)).sum(),
                        wrong_no_correct=((fbad[b] < 45) & (fgood[b] == 45)).sum(),
                        first_revisit_wrong=bad[0, b].any(1).sum(),
                        first_five_wrong=bad[:5, b].any((0, 2)).sum(),
                        positive_wrong=bad[:, b].sum(),
                        positive_correct=good[:, b].sum(),
                    )
                )
                for start in range(0, 45, 5):
                    idx = (slice(start, start + 5), b)
                    # Apply the same hypothetical one-test reward to the other policy.
                    ref = eight[1 + start // 5, b]
                    ref_ok = ref == "1" * 10
                    ref_miss = np.char.startswith(ref, "1") & ~ref_ok
                    assert ref.size == err[idx].size
                    windows.append(
                        dict(
                            **common,
                            start=81 + 16 * start,
                            end=160 + 16 * start,
                            n=err[idx].size,
                            paid=w[idx].sum(),
                            correct=full[idx].sum(),
                            wrong_paid=err[idx].sum(),
                            positive_wrong=bad[idx].sum(),
                            positive_correct=good[idx].sum(),
                            four_wrong_paid=err[idx].all(2).sum(),
                            groups=err[idx].shape[0] * b.sum(),
                            paid_fail_reserve=audit_fail[idx].sum(),
                            completed=complete[idx].sum(),
                            eight_arm_would_pass_one_but_fail_ten=ref_miss.sum(),
                            eight_arm_correct=ref_ok.sum(),
                        )
                    )
            if depth != 8:
                continue
            n = groups["zero_with_pass"].sum()

            def rank_weights(x):
                threshold = np.sort(x)[-n]
                ties = x == threshold
                return (x > threshold) + ties * (
                    (n - (x > threshold).sum()) / ties.sum()
                )

            for method, wt in [
                ("joint", groups["zero_with_pass"].astype(float)),
                ("difficulty_only", rank_weights(-k)),
                ("wrong_count", rank_weights(j - k)),
                ("random", np.full(512, n / 512)),
            ]:
                assert np.isclose(wt.sum(), n)
                p8 = positives(strong)

                def weighted(a):
                    return (a.sum((0, 2)) @ wt).round(4)

                controls.append(
                    dict(
                        calibration=source,
                        rule=method,
                        selected=n,
                        selected_positive_wrong=weighted(bad),
                        selected_positive_correct=weighted(good),
                        after_eight_wrong=bad.sum()
                        - weighted(bad)
                        + weighted(p8 & ~full),
                        after_eight_correct=good.sum()
                        - weighted(good)
                        + weighted(p8 & full),
                    )
                )
    write("order.csv", summaries)
    write("windows.csv", windows)
    write("controls.csv", controls)


if __name__ == "__main__":
    main()
