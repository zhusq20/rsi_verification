"""Shared permutation decomposition for the two online training branches.

For a *fixed list* of priority sets, integrate out the shared permutations.
The list on T is an outcome of previous actions. This is a diagnostic reference
distribution, not a randomization test for a change to the training policy.
"""

from collections import Counter, defaultdict
from functools import lru_cache
from math import comb, isclose
import numpy as np

from diagnostics import RESULTS, table, write_csv
from freeze import SEED
from selection import FIRST, LAST, QUOTA

DEST = RESULTS / f"pilot-{SEED}"


def hg(n, good, draw):
    """Hypergeometric mass, including the empty population when draw is zero."""
    assert 0 <= good <= n and 0 <= draw <= n
    for t in range(max(0, draw + good - n), min(good, draw) + 1):
        yield t, comb(good, t) * comb(n - good, draw - t) / comb(n, draw)


@lru_cache(None)
def joint(n, total_good, eligible, eligible_good):
    """Law of (R passes, T passes, displaced slots, added passes, removed passes)."""
    q = QUOTA
    pmf = Counter()
    for already, p in hg(n, eligible, q):
        replaced = min(eligible, q) - already
        for common_ok, u in hg(eligible, eligible_good, already):
            for other_ok, v in hg(
                n - eligible, total_good - eligible_good, q - already
            ):
                for added, a in hg(
                    eligible - already, eligible_good - common_ok, replaced
                ):
                    for removed, b in hg(q - already, other_ok, replaced):
                        r = common_ok + other_ok
                        t = r + added - removed
                        pmf[r, t, replaced, added, removed] += p * u * v * a * b
    assert isclose(sum(pmf.values()), 1)
    return pmf


def pmfs(quality, targets):
    columns = ("R", "T", "displaced", "added", "removed", "difference")
    out = {k: np.array([1.0]) for k in columns}
    for s in range(FIRST, LAST + 1):
        keys = targets[s]
        p = joint(
            len(quality),
            sum(quality.values()),
            len(keys),
            sum(quality[k] for k in keys),
        )
        masses = {k: np.zeros(2 * QUOTA + 1) for k in columns}
        for (r, t, d, u, v), val in p.items():
            for k, x in zip(columns, (r, t, d, u, v, t - r), strict=True):
                masses[k][x + QUOTA] += val
        for k in columns:
            out[k] = np.convolve(out[k], masses[k])
    return out


def slot_rows():
    bank = {
        (r["id"], int(r["show"])): r
        for r in table(RESULTS / "fixed-A/prompt_weights.csv")
    }
    tags = {
        (r["id"], int(r["show"])): r["program"]
        for r in table(RESULTS / "archive/candidates.csv")
        if r["trajectory"] == "A-42" and int(r["first"])
    }
    expanded = {
        r["program"]: int(r["expanded"])
        for r in table(RESULTS / "upstream/expanded-archive.csv")
    }
    assert set(tags) == set(bank) and len(bank) == 420
    targets = defaultdict(set)
    for r in table(RESULTS / f"online-{SEED}-T/events.csv"):
        if int(r["covered"]):
            targets[int(r["step"])].add((r["id"], int(r["show"])))
    arms = defaultdict(dict)
    for r in table(DEST / "replays.csv"):
        k = r["id"], int(r["show"])
        assert r["tokens"] == bank[k]["tokens"] and r["strict"] == bank[k]["strict"]
        arms[int(r["step"]), r["model"]][k] = r
    result = []
    for step in range(FIRST, LAST + 1):
        a = arms[step, "R"]
        b = arms[step, "T"]
        assert len(a) == len(b) == QUOTA
        same = set(a) & set(b)
        target = targets[step]
        assert target.intersection(a) <= same
        assert set(b) - same <= target and (set(a) - same).isdisjoint(target)
        assert (set(b) - target) <= same
        for group, members in [
            ("common", same),
            ("R_only", set(a) - same),
            ("T_only", set(b) - same),
        ]:
            for k in sorted(members):
                h = tags[k]
                result.append(
                    dict(
                        step=step,
                        partition=group,
                        id=k[0],
                        show=k[1],
                        program=h,
                        target=int(k in target),
                        **{
                            f: int(bank[k][f])
                            for f in (
                                "tokens",
                                "strict",
                                "public",
                                "hidden",
                                "covered",
                                "past_visits",
                            )
                        },
                        expanded=expanded[h],
                    )
                )
    write_csv(DEST / "slot-membership.csv", result)
    summary = []
    for start, end in [(FIRST, LAST)] + [
        (i, i + 24) for i in range(FIRST, LAST + 1, 25)
    ]:
        block = [r for r in result if start <= r["step"] <= end]
        for name in ("common", "R_only", "T_only", "R", "T"):
            rows = [
                r
                for r in block
                if r["partition"] == name
                or (name in ("R", "T") and r["partition"] in {"common", name + "_only"})
            ]
            cs = Counter((r["id"], r["show"]) for r in rows)
            v = dict(
                start=start,
                end=end,
                group=name,
                slots=len(rows),
                tasks=len({k[0] for k in cs}),
                prompts=len(cs),
                max_reuse=max(cs.values(), default=0),
                **{
                    f: sum(r[f] for r in rows)
                    for f in (
                        "tokens",
                        "target",
                        "strict",
                        "public",
                        "hidden",
                        "expanded",
                    )
                },
            )
            summary.append(v)
            if start == FIRST and end == LAST:
                print(v)
    write_csv(DEST / "slot-summary.csv", summary)
    draws = {r["group"]: r for r in summary if r["end"] == LAST and r["start"] == FIRST}
    diagnostics = []
    for field in ("strict", "expanded"):
        quality = {
            k: (int(v[field]) if field == "strict" else expanded[tags[k]])
            for k, v in bank.items()
        }
        actual = {
            "R": draws["R"][field],
            "T": draws["T"][field],
            "displaced": draws["T_only"]["slots"],
            "added": draws["T_only"][field],
            "removed": draws["R_only"][field],
            "difference": draws["T"][field] - draws["R"][field],
        }
        for col, p in pmfs(quality, targets).items():
            assert isclose(sum(p), 1)
            n = QUOTA * (LAST - FIRST + 1)
            values = np.arange(-n, n + 1)
            assert np.count_nonzero(p[values == actual[col]])
            mean = float(values @ p)
            qs = values[np.searchsorted(np.cumsum(p), [0.025, 0.5, 0.975])]
            row = dict(
                test=field,
                column=col,
                actual=actual[col],
                expectation=mean,
                sd=float(np.sqrt((values - mean) ** 2 @ p)),
                q025=qs[0],
                median=qs[1],
                q975=qs[2],
            )
            diagnostics.append(row)
            if field == "strict":
                print(row)
    write_csv(DEST / "slot-reference.csv", diagnostics)


if __name__ == "__main__":
    slot_rows()
