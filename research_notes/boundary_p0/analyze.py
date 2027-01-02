"""Question-paired audit. Keep invalid answers in all denominators."""

import csv
from collections import defaultdict
import numpy as np
from samples import HERE, questions, contrasts, MODELS


def read(name):
    with (HERE / name).open() as f:
        yield from csv.DictReader(f)


def key(d):
    return tuple(int(d[k]) for k in ("model", "n", "slot"))


def compute():
    qs = questions()
    metrics = defaultdict(lambda: np.zeros((5, len(qs)), dtype=int))
    skipped = {(*key(d), int(d["idx"])): d["after"] for d in read("ablate.csv")}
    replayed = {(*key(d), d["contrast"]): d for d in read("replay.csv")}
    assert len(replayed) == 41332
    seen = set()
    for d in read("source.csv"):
        m, n, i = key(d)
        assert key(d) not in seen and m in range(5) and i in range(16)
        seen.add(key(d))
        q = qs[n]
        s = d["scores"]
        b = q["b"]
        a = s[1] == "P"
        wrong = "W" in s[4:]
        hit = d["hit_a"] == "1"
        same = d["same_literal"] == "1"

        def record(name, yes):
            metrics[name][m, n] += int(yes)

        record("A", a)
        record("flat", d["flat_literal"] == "1")
        record("eq", d["eq"] == "1")
        record("literal", hit)
        record("literal_pass", hit and a)
        record("literal_pass_wrong", hit and a and wrong)
        record("literal_pass_all", hit and s == "P" * 8)
        record("A_wrong", a and wrong)
        record("A_wrong_other", a and wrong and not hit)
        record("all8", s == "P" * 8)
        if hit:
            u = skipped.pop((m, n, i, 1))
        else:
            u = s[1]
        record("pass_lost", hit and a and u == "W")
        record("pass_crash", hit and a and u == "X")
        record("pass_kept", hit and a and u == "P")
        record("repaired_A", hit and not a and u == "P")
        record("A_after", u == "P")
        record("branch_net_gain", int(a) - int(u == "P"))
        record("A_wrong_after", u == "P" and wrong)
        record("A_wrong_branch_gain", (int(a) - int(u == "P")) * int(wrong))
        if b is not None:
            t = s[b]
            v = skipped.pop((m, n, i, b)) if d["hit_b"] == "1" else t
            pw = {s[1], t} == {"P", "W"}
            record("B", t == "P")
            record("both", a and t == "P")
            record("pw", pw)
            record("pw_AminusB", int(a) - int(t == "P"))
            record("pw_a", a and t == "W")
            record("pw_b", s[1] == "W" and t == "P")
            record("pw_branch", pw and same)
            record("pw_branch_repaired", pw and same and u == v == "P")
            record("pw_other", pw and not same)
            record("pw_branch_same", pw and same and (u, v) == (s[1], t))
        for k, j, failed in contrasts(q, s):
            r = replayed.pop((m, n, i, k))
            assert r["code_sha256"] == d["code_sha256"] and (
                int(r["pass_idx"]),
                int(r["wrong_idx"]),
            ) == (j, failed)
            stable = r["stable"] == "1"
            equal = r["same"] == "1"
            record(k + "_unstable", not stable)
            record(k + "_repeat", equal)
            record(k + "_repeat01", equal and r["pass01"] == "1")
            record(k + "_changed", stable and not equal)
            record(
                k + "_empty",
                stable
                and r["wrong_sha256"]
                == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            )
            if k == "pair" and same:
                assert equal
    assert not skipped and not replayed and len(seen) == 5 * 918 * 16
    paired = np.array([q["b"] is not None for q in qs])
    for v in metrics.values():
        assert v.max() <= 16
    assert np.array_equal(
        metrics["literal_pass"],
        metrics["pass_lost"] + metrics["pass_crash"] + metrics["pass_kept"],
    )
    assert np.array_equal(
        metrics["pw"],
        metrics["pair_repeat"] + metrics["pair_changed"] + metrics["pair_unstable"],
    )
    with (HERE / "by_question.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["n", "cf_id", "b_index", "model", *metrics.keys()])
        for n, q in enumerate(qs):
            for m in range(5):
                w.writerow(
                    [
                        n,
                        q["cf_id"],
                        q["b"],
                        MODELS[m],
                        *[v[m, n] for v in metrics.values()],
                    ]
                )
    with (HERE / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "set",
                "metric",
                "questions",
                *MODELS,
                "base_pct",
                "regular_pct",
                "minimum_pct",
                "delta42_pp",
                "delta137_pp",
                "mean_pp",
                "lo95",
                "hi95",
            ]
        )
        for label, mask in [
            ("paired", paired),
            ("all", np.ones(len(qs), bool)),
            ("unpaired", ~paired),
            ("one_field", np.array([len(q["tests"][1][0].split()) == 1 for q in qs])),
            (
                "equal_tokens",
                np.array(
                    [
                        q["b"] is not None
                        and len(q["tests"][1][0].split())
                        == len(q["tests"][q["b"]][0].split())
                        for q in qs
                    ]
                ),
            ),
        ]:
            N = int(mask.sum())
            rng = np.random.default_rng(75231)
            weights = rng.multinomial(N, np.ones(N) / N, size=5000) / N
            for k, v in metrics.items():
                if label in ("all", "unpaired", "one_field") and (
                    k in ("B", "both") or k.startswith(("pw", "pair"))
                ):
                    continue
                t = v[:, mask]
                d = (t[[2, 4]] - t[[1, 3]]) * 100 / 16
                avg = d.mean(0)
                rates = t.mean(1) * 100 / 16
                vals = [
                    rates[0],
                    rates[[1, 3]].mean(),
                    rates[[2, 4]].mean(),
                    *d.mean(1),
                    avg.mean(),
                    *np.percentile(weights @ avg, [2.5, 97.5]),
                ]
                w.writerow([label, k, N, *t.sum(1), *[round(x, 5) for x in vals]])


if __name__ == "__main__":
    compute()
