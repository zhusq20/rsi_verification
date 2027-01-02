"""Task-paired inference on a fixed set of policies and a held-out problem split."""

import numpy as np
from game import OUT, ARMS, BASE, STEPS, CHECKS, lines, read, save, digest, load
from eval_game import tasks, check, N
from report import measure, write
from token_budget import likelihood, LIMITS
from training_game import main as training


def collect(a, step):
    old = a == "S" or (step == 96 and a in "PR")
    root = BASE / a if old else OUT / a / f"at-{step}"
    table = []
    for n, qs, seed in tasks():
        rows = lines(root / f"eval-{n:04d}.jsonl")
        if old:
            rows = rows[: len(qs) * N]
        check(rows, qs, seed)
        for j, q in enumerate(qs):
            group = rows[j * N : (j + 1) * N]
            metrics = measure(group)
            assert all(r["stopped"] or "I" in r["scores"] for r in group)
            vals = likelihood(
                [r["length"] for r in group], [r["scores"] == "PPPPPPPP" for r in group]
            )
            assert np.isclose(vals[-1], metrics["pass8"]) and all(np.diff(vals) >= 0)
            metrics.update({f"budget_{n}": v for n, v in zip(LIMITS, vals)})
            metrics["weak_pass"] = sum(r["scores"][:4] == "PPPP" for r in group) / N
            metrics["audit_wrong"] = sum("W" in r["scores"][4:] for r in group) / N
            table.append(dict(id=q["id"], arm=a, step=step, **metrics))
    assert len(table) == len({t["id"] for t in table}) == 918
    return table


def bootstrap(n):
    return np.random.default_rng(421).multinomial(n, np.full(n, 1 / n), 10000) / n


def stats(table, weights):
    keys = list(table[0])[3:]
    x = np.array([[r[k] for k in keys] for r in table])
    raw = np.vstack((x.mean(0), weights @ x))
    m = {k: raw[:, j] for j, k in enumerate(keys)}
    m["partial_stopped"] = m["partial"] / (1 - m["truncated"])
    m["partial_pass"] = m["partial"] / m["single"]
    m["wrong_weak_pass"] = m["all_weak_wrong"] / m["weak_pass"]
    m["full_stopped"] = m["full"] / (1 - m["truncated"])
    assert all(np.all(np.isfinite(v)) for v in m.values())
    return m


def contrast(name, diff):
    result = []
    for k, x in diff.items():
        v = x * (1 if k == "mean_length" else 100)
        lo4, lo, hi, hi4 = np.percentile(v[1:], [0.625, 2.5, 97.5, 99.375])
        result.append(
            dict(contrast=name, metric=k, estimate=v[0], lo=lo, hi=hi, lo4=lo4, hi4=hi4)
        )
    return result


def main():
    assert set(q["id"] for q in load("test")).isdisjoint(q["id"] for q in load("train"))
    training()
    w = bootstrap(918)
    data = {}
    allrows = []
    means = []
    for a, t in [("S", 0)] + [(a, t) for t in CHECKS for a in ARMS]:
        rows = collect(a, t)
        if allrows:
            assert [r["id"] for r in rows] == [r["id"] for r in allrows[:918]]
        allrows.extend(rows)
        m = data[a, t] = stats(rows, w)
        means.append(
            dict(arm=a, step=t, n=len(rows), **{k: x[0] for k, x in m.items()})
        )
    write("questions.csv", allrows)
    write("means.csv", means)
    results = []
    keys = data["S", 0].keys()
    for a in ARMS:
        for b in "SRPHM":
            if b == a:
                continue
            d = {}
            for t in CHECKS:
                d[t] = {
                    k: data[a, t][k] - data[b, 0 if b == "S" else t][k] for k in keys
                }
                results.extend(contrast(f"{a}-{b}@{t}", d[t]))
            results.extend(
                contrast(f"{a}-{b}@change", {k: d[STEPS][k] - d[96][k] for k in keys})
            )
    write("contrasts.csv", results)
    primary = [
        r
        for r in results
        if r["contrast"] in ("M-H@192", "M-H@change")
        and r["metric"] in ("partial", "full")
    ]
    assert len(primary) == 4
    joint = all(
        r["hi4"] < 0 if r["metric"] == "partial" else r["lo4"] > 0
        for r in primary
        if r["contrast"] == "M-H@192"
    )
    reversal = {}
    for metric in ("partial", "full"):
        early, late, c = [
            next(
                r
                for r in results
                if r["contrast"] == f"M-H@{n}" and r["metric"] == metric
            )
            for n in (96, 192, "change")
        ]
        reversal[metric] = bool(
            early["estimate"] * late["estimate"] < 0 and (c["lo4"] > 0 or c["hi4"] < 0)
        )
    names = [
        "plan.json",
        "training.csv",
        "trace.csv",
        "replay.csv",
        "questions.csv",
        "means.csv",
        "contrasts.csv",
    ]
    save(
        OUT / "result.json",
        dict(
            primary=primary,
            joint_192=bool(joint),
            reversal=reversal,
            sha={name: digest(OUT / name) for name in names},
            models={
                f"{a}-{t}": read(
                    (BASE if a in "PR" and t == 96 else OUT) / a / f"model-{t}.json"
                )["raw"]
                for a in ARMS
                for t in CHECKS
            },
        ),
    )
    print(primary, flush=True)


if __name__ == "__main__":
    main()
