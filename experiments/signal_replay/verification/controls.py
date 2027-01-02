"""Independent reconstruction of the matched scoring controls and factorial contrasts."""

from collections import Counter, defaultdict
from statistics import mean
from . import ROOT, PILOT, group, matches, obj, rows, sha, total, validated_csv

ORDER = "WUMS"


def training(seed):
    folder = ROOT / f"factorial-{seed}"
    batches = group(rows(folder / "training.csv"), "model")
    summaries = {r["model"]: r for r in rows(folder / "training-summary.csv")}
    assert len(summaries) == 4 and batches.keys() == summaries.keys() == set(ORDER)
    for f in ("tests", "generated"):
        assert len({v[0][f] for v in batches.values()}) == 1
    out = []
    for m in ORDER:
        g = batches[m]
        assert [int(t["step"]) for t in g] == list(range(301, 401))
        for t in g:
            assert (
                total([t], "all_shown")
                == sum(int(t[k]) for k in ("recoverable", "stalled", "all_both"))
                <= 32
            )
            assert (
                int(t["active_full"]) + int(t["active_other"]) == int(t["active"]) <= 32
            )
            assert int(t["active_full"]) == (int(t["recoverable"]) if m in "US" else 0)
            assert int(t["updated"]) == int(int(t["active"]) > 0)
            assert int(t["covered"]) <= int(t["stalled"]) <= int(t["all_zero"]) <= 32
            assert 0 <= int(t["both"]) <= int(t["shown"]) <= 128
        for f in (
            "shown",
            "both",
            "active",
            "all_shown",
            "all_zero",
            "recoverable",
            "stalled",
            "all_both",
            "active_full",
            "active_other",
            "zero_reward",
            "covered",
            "literal",
            "tokens",
            "invalid",
            "cutoff",
            "updated",
        ):
            assert total(g, f) == int(summaries[m][f])
        out.append([total(g, k) for k in ("active", "stalled", "covered", "updated")])
    if seed == 42:
        assert out == [
            [518, 1429, 348, 100],
            [795, 1288, 254, 100],
            [213, 1042, 172, 91],
            [493, 905, 127, 100],
        ]
    return out


def measures(panel, seed):
    folder = ROOT / f"factorial-{seed}"
    target = defaultdict(dict)
    if panel == "probe":
        p = ROOT / "train-small/probe"
        paths = [p / "ASRT", p / "WUM"] if seed == 42 else [p / f"s{seed}/SWUM"]
        for src in paths:
            for r in validated_csv(src):
                if r["model"] in ORDER:
                    target[r["model"]][r["id"], r["show"]] = r
    else:
        meta = "original" if panel == "behavior" else panel
        detail = obj(folder / f"{meta}-manifest.json")
        src = folder / f"{panel}.csv"
        assert detail["files"][src.name] == sha(src)
        if panel == "behavior":
            evidence = obj(folder / "evidence.json")
            confirmed = {
                r["id"]
                for r in rows(PILOT / "behavior.csv")
                if r["model"] == "A" and int(r["confirmed"])
            }
            assert len(confirmed) == 25
        else:
            checks = {
                (t["model"], t["id"]): t
                for t in rows(folder / f"development/{panel}/programs.csv")
            }
        for r in rows(src):
            m, k = r["model"], r["id"]
            if m not in ORDER:
                continue
            if panel == "behavior":
                assert int(r["initial"]) == int(k in confirmed)
                assert int(r["new"]) + int(r["retained"]) == int(r["confirmed"])
                assert int(r["confirmed"]) == int(r["state"] == "confirmed")
                if r["hash"] and r["hash"] in evidence:
                    assert r["state"] == evidence[r["hash"]]["state"]
            else:
                z = checks.pop((m, k))
                assert r["strict"] == z["strict"]
                assert (
                    int(z["intersection"])
                    == int(z["expanded"]) * int(z["constructed"])
                    <= int(r["strict"])
                )
                r.update(z)
            target[m][k, -1] = r
        if panel != "behavior":
            assert not checks
    size = {"original": 214, "behavior": 77, "supplement": 256, "probe": 800}[panel]
    assert set(target) == set(ORDER) and len(target["W"]) == size
    assert all(target[m].keys() == target["W"].keys() for m in ORDER)
    return target


def delta(z):
    w, u, m, s = z
    return {
        "S-W": s - w,
        "U-W": u - w,
        "S-M": s - m,
        "M-W": m - w,
        "S-U": s - u,
        "U-M": u - m,
        "full": (u + s - w - m) / 2,
        "other": (m + s - w - u) / 2,
        "interaction": s - u - m + w,
    }


def verify_panel(panel, seeds):
    folder = ROOT / "scoring" / "-".join(map(str, seeds)) / panel
    info = obj(folder / "analysis.json")
    assert info["seeds"] == list(seeds) and info["order"] == ORDER
    assert all(sha(ROOT / n) == h for n, h in info["inputs"].items())
    assert all(sha(folder / (n + ".csv")) == h for n, h in info["outputs"].items())
    data = [measures(panel, s) for s in seeds]
    keys = list(data[0]["W"])
    assert all(d["W"].keys() == set(keys) for d in data)
    sizes = Counter(k for k, j in keys)
    summary = {
        (r["model"], r["metric"]): r
        for r in rows(folder / "summary.csv")
        if r["group"] == "all"
    }
    contrasts = {
        (r["contrast"], r["metric"]): r
        for r in rows(folder / "contrasts.csv")
        if r["group"] == "all"
    }
    indiv = {
        r["id"]: r for r in rows(folder / "by-question.csv") if r["group"] == "all"
    }
    metrics = [f for m, f in summary if m == "W"]
    n = len(keys)
    focus = {}
    for j, f in enumerate(metrics):
        scale = 100 if f != "length" else 1
        values = {
            m: [sum(float(t[f]) for t in d[m].values()) for d in data] for m in ORDER
        }
        for m, v in values.items():
            r = summary[m, f]
            matches(sum(v), r["sum"])
            assert n * len(seeds) == int(r["denominator"])
            matches(mean(v) * scale / n, r["value"])
        if f in ("strict", "confirmed", "intersection"):
            focus[f] = [int(sum(values[m])) for m in ORDER]
        ds = [
            delta([values[m][i] * scale / n for m in ORDER]) for i in range(len(seeds))
        ]
        for c in ds[0]:
            reported = contrasts[c, f]
            vs = [t[c] for t in ds]
            for s, v in zip(seeds, vs, strict=True):
                matches(v, reported[f"s{s}"])
            matches(mean(vs), reported["diff"])
            matches(min(vs), reported["min_seed"])
            matches(max(vs), reported["max_seed"])
        if j == 0:
            assert indiv.keys() == sizes.keys()
            weights = defaultdict(Counter)
            for d in data:
                for m in ORDER:
                    for (k, _), r in d[m].items():
                        weights[k][m] += float(r[f])
            for k, cnt in sizes.items():
                rec = indiv[k]
                assert f == rec["metric"] and int(rec["observations"]) == cnt
                arms = [weights[k][m] / (len(seeds) * cnt) for m in ORDER]
                for m, x in zip(ORDER, arms, strict=True):
                    matches(x, rec[m])
                for c, y in delta(arms).items():
                    matches(y * scale, rec[c])
    return focus


def controls(seeds=(42,), panels=("original", "supplement", "behavior", "probe")):
    reports = {panel: verify_panel(panel, seeds) for panel in panels}
    if tuple(seeds) == (42,):
        assert reports["original"] == dict(
            strict=[36, 37, 42, 46], intersection=[32, 35, 38, 36]
        )
        assert reports["supplement"] == dict(
            strict=[36, 38, 40, 40], intersection=[31, 37, 39, 37]
        )
        assert reports["behavior"]["confirmed"] == [39, 27, 22, 13]
        if "probe" in reports:
            assert reports["probe"] == dict(
                strict=[191, 223, 242, 256], intersection=[188, 216, 234, 244]
            )
    return reports
