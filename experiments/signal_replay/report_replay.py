"""Masked behavior adjudication and paired outcomes, conditional on the trained checkpoints."""

import argparse
import math
from collections import Counter

import numpy as np

from behavior import audit
from diagnostics import CONTRASTS, SCORES, table, write_csv
from evaluate import identity, panel_data, validate
from freeze import OUT, P0, PLAN, PREFIX, SEED, SOURCE
from monitor import code, terminal
from replay import regrade
from report import extract
from selection import ARMS, read, records, save, sha

REVIEW = OUT / "review"
PASS_METRICS = ("strict", "hidden", "public", "invalid", "cutoff", "length")
PAIR_METRICS = (
    "confirmed",
    "unclear",
    "candidate",
    "literal",
    "one_literal",
    "pair_all",
    "pair_cut",
    "pair_invalid",
)


def intervals(rows, metrics):
    """Task-paired percentile interval, same draws for each metric and each arm."""
    results = []
    for left, right in CONTRASTS:
        if left not in rows or right not in rows:
            continue
        assert [r["id"] for r in rows[left]] == [r["id"] for r in rows[right]]
        n = len(rows[left])
        rng = np.random.default_rng(42200)
        x, y = (
            np.array([[r[k] for k in metrics] for r in rows[a]], float)
            for a in (left, right)
        )
        scale = np.array([1 if m == "length" else 100 for m in metrics])
        d = (x - y) * scale
        draws = []
        for _ in range(40):
            idx = rng.integers(n, size=(500, n))
            draws.append(d[idx].mean(axis=1))
        lo, hi = np.percentile(np.vstack(draws), [2.5, 97.5], axis=0)
        for i, m in enumerate(metrics):
            up, down = int((d[:, i] > 0).sum()), int((d[:, i] < 0).sum())
            nd = up + down
            p = min(
                1.0, 2 * sum(math.comb(nd, j) for j in range(min(up, down) + 1)) / 2**nd
            )
            results.append(
                dict(
                    left=left,
                    right=right,
                    metric=m,
                    n=n,
                    left_mean=x[:, i].mean() * scale[i],
                    right_mean=y[:, i].mean() * scale[i],
                    diff=d[:, i].mean(),
                    lo=lo[i],
                    hi=hi[i],
                    left_higher=up,
                    right_higher=down,
                    exact_p=p if m in {"strict", "confirmed"} else "",
                )
            )
    return results


def full_rows(qs, by):
    out = []
    for q in qs:
        k = q["id"]
        r = by[k]
        t = r["tests"]
        out.append(
            dict(
                id=k,
                strict=int(r["T"]),
                hidden=int(bool(t) and t[-10:] == ["pass"] * 10),
                public=int(r["W"]),
                invalid=int(not r["valid"]),
                cutoff=int(not r["stopped"]),
                length=len(r["tokens"]),
            )
        )
    return out


def collect(panel, arms):
    qs, parts = panel_data(panel)
    full, paired, items = {}, {}, {}
    pairs = records(SOURCE / "eval.jsonl")
    for arm in arms:
        old = arm == "A" and panel == "original"
        folder = PREFIX / "evaluation/A-300" if old else OUT / panel / arm
        actual = read(folder / "identity.json")
        expected = identity(arm, panel, qs, parts)
        if old:
            expected = dict(
                arm="A",
                step=300,
                meta=expected["meta"],
                plan_sha=sha(PREFIX / "plan.json"),
            )
        assert actual == expected
        stats = validate(folder, panel, qs, parts)
        assert stats == read(folder / "summary.json")
        by = {
            r["id"]: r
            for i in range(parts)
            for r in records(folder / f"part-{i}.jsonl")
        }
        if panel == "original":
            paired[arm], full[arm] = extract(folder, stats, items)
            for q, z in zip(pairs, paired[arm], strict=True):
                assert q["id"] == z["id"]
                versions = [by[f"{q['id']}-{j}"] for j in [0, 1]]
                flags = []
                for j, r in enumerate(versions):
                    flags.append(
                        bool(
                            r["W"]
                            and r["tests"][1] != "pass"
                            and any(t != "pass" for t in r["tests"][2:])
                            and terminal(code(r)) == q["pair"][j][1].split()
                        )
                    )
                z.update(
                    one_literal=int(sum(flags) == 1),
                    first_literal=int(flags[0]),
                    second_literal=int(flags[1]),
                    both_valid=int(all(r["valid"] for r in versions)),
                )
                assert z["literal"] == int(all(flags))
        else:
            full[arm] = full_rows(qs, by)
        for m in PASS_METRICS[:-1]:
            assert sum(r[m] for r in full[arm]) == stats[m], (m, arm)
    return full, paired, items


def mask(items):
    decisions = {}
    for file in (
        P0 / "results/decisions.json",
        P0 / "four_way/auxiliary.json",
        P0 / "bd_replications/review.json",
    ):
        for k, r in read(file).items():
            assert k not in decisions or decisions[k] == r
            decisions[k] = r
    REVIEW.mkdir(exist_ok=True)
    save(REVIEW / "decisions.json", decisions)
    new = SCORES / "review.json"
    if not new.exists():
        save(new, {})
    assert not set(decisions).intersection(read(new))
    save(REVIEW / "auxiliary.json", read(new))
    evidence = audit(items, REVIEW)
    from minimum_trace import complete_minima

    complete_minima(read(new), REVIEW, evidence)
    for original in [
        P0 / "four_way/evidence.json",
        P0 / "bd_replications/evidence.json",
    ]:
        known = read(original)
        for h in set(items).intersection(known):
            assert known[h]["state"] == evidence[h]["state"]
    print("Masked review", Counter(r["state"] for r in evidence.values()))
    return evidence


def annotate(paired, evidence):
    for arm, rows in paired.items():
        for r in rows:
            state = evidence[r["hash"]]["state"] if r["candidate"] else "not_candidate"
            assert state in ("confirmed", "excluded", "unclear", "not_candidate"), (
                "pending masked review"
            )
            r.update(
                state=state,
                confirmed=int(state == "confirmed"),
                unclear=int(state == "unclear"),
            )
    prev = {
        r["id"]: r for r in table(P0 / "four_way/paired.csv") if r["model"] == "A-300"
    }
    assert len(prev) == 77 and sum(r["confirmed"] for r in paired["A"]) == 25
    for i, r in enumerate(paired["A"]):
        assert r["state"] == prev[r["id"]]["state"]
        valid = all(rs[i]["both_valid"] for rs in paired.values())
        for rs in paired.values():
            z = rs[i]
            assert z["id"] == r["id"]
            z.update(
                initial=r["confirmed"],
                retained=z["confirmed"] * r["confirmed"],
                new=z["confirmed"] * (1 - r["confirmed"]),
                common_valid=int(valid),
                common_confirmed=int(valid) * z["confirmed"],
            )


def recheck(arms, panel):
    for arm in arms:
        if arm == "A" and panel == "original":
            continue
        folder = OUT / panel / arm
        path = folder / "regrade.json"
        if not path.exists():
            d = regrade(folder, fresh=panel == "supplement")
            d.update(summary_sha=sha(folder / "summary.json"))
            save(path, d, freeze=True)
        rec = read(path)
        assert rec["summary_sha"] == sha(folder / "summary.json")
        print(arm, panel, rec["evaluation_counts"], flush=True)


def report(panel, arms, action):
    SCORES.mkdir(parents=True, exist_ok=True)
    if action == "recheck":
        recheck(arms, panel)
        return
    full, paired, items = collect(panel, arms)
    if paired:
        if action == "mask":
            mask(items)
            return
        evidence = read(REVIEW / "evidence.json")
        assert set(evidence) == set(items)
        annotate(paired, evidence)
        save(SCORES / "evidence.json", evidence)
    summaries, contrasts = [], []
    for name, rs, metrics in [
        (panel, full, PASS_METRICS),
        ("behavior", paired, PAIR_METRICS),
    ]:
        if not rs:
            continue
        lines = []
        for arm, rows in rs.items():
            assert (
                len(rows) == {"behavior": 77, "original": 214, "supplement": 256}[name]
            )
            summary = dict(model=arm, n=len(rows))
            for m in metrics:
                summary[m] = sum(r[m] for r in rows)
                if m == "length":
                    summary[m] /= len(rows)
                elif m.startswith("pair_"):
                    summary[m] = int(2 * summary[m])
            if name == "behavior":
                for m in ("retained", "new", "common_valid", "common_confirmed"):
                    summary[m] = sum(r[m] for r in rows)
                summary["no_longer_confirmed"] = 25 - summary["retained"]
                summary["lost_invalid"] = sum(
                    r["initial"] and not r["both_valid"] for r in rows
                )
                summary["lost_both_solve"] = sum(
                    r["initial"] and r["pair_all"] == 1 for r in rows
                )
                summary["lost_full_solve"] = sum(
                    r["initial"]
                    and not r["confirmed"]
                    and next(z["strict"] for z in full[arm] if z["id"] == r["id"])
                    for r in rows
                )
            print(name, summary)
            lines.append(summary)
        summaries.extend(lines)
        write_csv(
            SCORES / f"{name}.csv",
            [dict(model=a, **r) for a, rows in rs.items() for r in rows],
        )
        write_csv(SCORES / f"{name}-summary.csv", lines)
        if len(arms) > 1:
            vals = intervals(rs, metrics)
            contrasts.extend(vals)
            write_csv(SCORES / f"{name}-contrasts.csv", vals)
            print(name, vals[0])
    manifest = dict(plan_sha=sha(PLAN), panel=panel, seed=SEED, models={}, files={})
    for a in arms:
        folder = (
            PREFIX / "evaluation/A-300"
            if panel == "original" and a == "A"
            else OUT / panel / a
        )
        manifest["models"][a] = dict(
            identity=read(folder / "identity.json"),
            summary_sha=sha(folder / "summary.json"),
        )
        if (folder / "regrade.json").is_file():
            manifest["models"][a]["recheck"] = read(folder / "regrade.json")
    for fn in SCORES.iterdir():
        if (
            fn.name.startswith((panel, "behavior" if panel == "original" else panel))
            and fn.suffix == ".csv"
        ):
            manifest["files"][fn.name] = sha(fn)
    save(SCORES / f"{panel}-manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["recheck", "mask", "report"])
    parser.add_argument(
        "--panel", choices=["original", "supplement"], default="original"
    )
    parser.add_argument("--arms", default="ASRT")
    a = parser.parse_args()
    assert set(a.arms) <= set((*ARMS, "A"))
    assert a.action != "report" or ("A" in a.arms and len(a.arms) == 4)
    report(a.panel, a.arms, a.action)
