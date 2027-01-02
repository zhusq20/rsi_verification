"""Exact percentile check for paired binary differences under question resampling."""

from collections import Counter
from diagnostics import SCORES, table, write_csv, RESULTS
from selection import save


def discrete_band(changes):
    """Exact n-fold convolution. Every bootstrap resample has denominator n**n."""
    n = len(changes)
    assert n > 0 and set(changes) <= {-1, 0, 1}
    hist = Counter(changes)
    counts = [1]
    for _ in range(n):
        new = [0] * (len(counts) + 2)
        for i, num in enumerate(counts):
            for outcome, weight in hist.items():
                new[i + 1 + outcome] += num * weight
        counts = new
    assert sum(counts) == n**n

    def q(p):
        s = 0
        for i, count in enumerate(counts):
            if (s + count) * 40 >= p * n**n:
                return (i - n) * 100 / n, s / n**n, (s + count) / n**n
            s += count
        raise ValueError

    return q(1), q(39)


def audit():
    out = []
    for name, metric in (
        ("original", "strict"),
        ("supplement", "strict"),
        ("behavior", "confirmed"),
    ):
        data = table(SCORES / f"{name}.csv")
        for r in table(SCORES / f"{name}-contrasts.csv"):
            if r["metric"] != metric:
                continue
            a, b = r["left"], r["right"]
            x, y = (
                {r["id"]: int(r[metric]) for r in data if r["model"] == m}
                for m in (a, b)
            )
            assert set(x) == set(y)
            lo, hi = discrete_band([x[k] - y[k] for k in x])
            result = dict(
                panel=name,
                metric=metric,
                a=a,
                b=b,
                n=len(x),
                lo_draws=r["lo"],
                lo=lo[0],
                cdf_previous_lo=lo[1],
                cdf_lo=lo[2],
                hi_draws=r["hi"],
                hi=hi[0],
                cdf_previous_hi=hi[1],
                cdf_hi=hi[2],
            )
            if a + b == "TR":
                print(result)
            out.append(result)
    write_csv(SCORES / "exact-bootstrap.csv", out)
    for panel in ("original", "supplement"):
        aux = table(RESULTS / f"development/{panel}/contrasts.csv")
        for r in table(SCORES / f"{panel}-contrasts.csv"):
            if r["metric"] != "strict":
                continue
            q = next(
                z
                for z in aux
                if z["a"] == r["left"]
                and z["b"] == r["right"]
                and z["keep"] == "all"
                and z["metric"] == "original"
                and z["stage"] == "pilot"
            )
            for label in ["lo", "hi", "diff"]:
                assert (
                    abs(
                        float(r[label])
                        - float(q["diff_pp" if label == "diff" else label])
                    )
                    < 1e-10
                )
    save(
        SCORES / "bootstrap-order.json",
        dict(
            order="Original panel order as in primary comparison, restricted to the retained IDs for each pilot sensitivity.",
            draws=20000,
            seed=42200,
            checks=12,
            earlier_auxiliary="Exploratory secondary tables initially sorted question IDs lexicographically. This changed some simulated discrete percentile endpoints. The primary draws and all point estimates are unchanged.",
        ),
    )


if __name__ == "__main__":
    audit()
