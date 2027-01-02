"""Rescore both arms by both rubrics. Preserve per-question pairs across visits."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from pairs import ARMS, SEEDS, ROOT, BATCH, DRAWS, schedule, load, read, save, sha
from speed_audit import DEST, CODES, N_STEPS, SAMPLES, cases

BANDS = ("0", "1-7", "8-16")
FEATURES = (
    "r",
    "b",
    "rf",
    "bf",
    "rw",
    "bw",
    "r2",
    "b2",
    "four",
    "eight",
    "extra",
    "timeout",
)
STATS = (
    "specific",
    "difference_R",
    "difference_B",
    "all8",
    "all8_R",
    "all8_B",
    "wrong_only",
    "rewarded_fail",
    "other_fail",
    "preference",
    "spare_pair",
    "all4",
    "timed_out",
    "paid_pass",
    "matched_pass",
)
REPS = 5000


def feature(code):
    """Each row contributes even when invalid or when neither input passes."""
    assert set(code) <= set("PWIRT") and len(code) in (4, 8)
    r, b = (int(c == "P") for c in code[:2])
    extra = code[4:]
    fails = len(extra) == 4 and extra != "PPPP"
    wrong = "W" in extra
    spare = code[2:4] != "PP"
    return (
        r,
        b,
        r * fails,
        b * fails,
        r * wrong,
        b * wrong,
        r * spare,
        b * spare,
        int(code[:4] == "PPPP"),
        int(code == "P" * 8),
        int(extra == "PPPP"),
        int("T" in code),
    )


def compare(x):
    """x has axes arm, question, visit, feature (averaged within question)."""
    assert x.shape[0] == 2
    r, b, rf, bf, rw, bw, r2, b2, four, eight, extra, timeout = np.moveaxis(x, -1, 0)

    def gap(a, c):
        return ((a[0] - a[1]) + (c[1] - c[0])) / 2

    rewarded = (rf[0] + bf[1]) / 2
    other = (rf[1] + bf[0]) / 2
    paid = (r[0] + b[1]) / 2
    matched = (r[1] + b[0]) / 2
    assert np.allclose(gap(rf, bf), rewarded - other)
    assert np.allclose(gap(r, b), paid - matched)
    return dict(
        zip(
            STATS,
            (
                gap(rf, bf),
                rf[0] - rf[1],
                bf[1] - bf[0],
                eight.mean(0),
                eight[0],
                eight[1],
                gap(rw, bw),
                rewarded,
                other,
                2 * gap(r, b),
                gap(r2, b2),
                four.mean(0),
                timeout.mean(0),
                paid,
                matched,
            ),
            strict=True,
        )
    )


def verify_file(src, rows, dst, tests, counter, arm):
    doc = json.loads(dst.read_text())
    assert [sha(f) for f in src] == doc["files"]
    for r, (key, seed, code) in zip(rows, doc["rows"], strict=True):
        assert (key, seed) == (r["id"], r["seed"]) and len(code) == len(tests[key])
        counter["programs"] += 1
        counter["checks"] += len(code)
        if "status" in r:
            j = ARMS.index(arm)
            counter["status_change"] += CODES[r["status"]] != code[j]
            counter["pass_change"] += int(code[j] == "P") != r["reward"]
        else:
            orig = "".join(CODES[s] for s in r["statuses"])
            counter["status_change"] += orig != code[:4]
            counter["pass_change"] += any(
                (a == "P") != (b == "P") for a, b in zip(orig, code[:4], strict=True)
            )
        yield key, feature(code)


def training(seed, visits, tests, counter):
    qs = load("train")
    n = len(qs)
    order = schedule(seed)
    assert n == 400 and len(order) == BATCH * N_STEPS
    pos = {q["id"]: i for i, q in enumerate(qs)}
    tensor = np.zeros((2, n, visits, len(FEATURES)))
    for a, arm in enumerate(ARMS):
        src = ROOT / str(seed) / arm
        dst = DEST / str(seed) / arm
        count = np.zeros((n, visits), dtype=int)
        for step in range(1, (visits * n + BATCH - 1) // BATCH + 1):
            files = [src / f"paid-{step}-{rank}.jsonl" for rank in (0, 1)]
            rows = [r for f in files for r in read(f)]
            assert len(rows) == BATCH * SAMPLES
            batch = verify_file(
                files, rows, dst / f"audit-{step}.json", tests, counter, arm
            )
            for j, (key, f) in enumerate(batch):
                i = (step - 1) * BATCH + j // SAMPLES
                assert order[i]["id"] == key
                assert (
                    rows[j]["seed"] == seed * 1000000 + step * 128 + j
                    and rows[j]["slot"] == j % 4
                )
                if j % 4 == 0:
                    group = rows[j : j + 4]
                    varying = len({r["reward"] for r in group}) == 2
                    assert all(
                        r["size"] == 4
                        and (r["adv"] != 0) == varying
                        and (not varying or (r["adv"] > 0) == bool(r["reward"]))
                        for r in group
                    )
                v = i // n
                if v < visits:
                    tensor[a, pos[key], v] += f
                    count[pos[key], v] += 1
        assert np.all(count == SAMPLES)
    return compare(tensor / SAMPLES)


def final(seed, part, tests, counter):
    qs = load(part)
    pos = {q["id"]: i for i, q in enumerate(qs)}
    tensor = np.zeros((2, len(qs), 1, len(FEATURES)))
    k = DRAWS[part]
    for a, arm in enumerate(ARMS):
        src = ROOT / str(seed) / arm / "evaluation"
        dst = DEST / str(seed) / arm
        seen = set()
        for rank in (0, 1):
            for off in range(0, len(qs[rank::2]), 16):
                f = src / f"{part}-{rank}-{off}.jsonl"
                rows = read(f)
                for j, (key, m) in enumerate(
                    verify_file([f], rows, dst / f"{f.stem}.json", tests, counter, arm)
                ):
                    assert pos[key] == rank + 2 * (off + j // k)
                    slot = rows[j]["slot"]
                    assert slot == j % k and (key, slot) not in seen
                    seen.add((key, slot))
                    tensor[a, pos[key], 0] += m
        assert len(seen) == len(qs) * k
    return compare(tensor / k)


def ci(value, samples):
    lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)
    return np.stack((value, lo, hi), axis=-1).tolist()


def summarize(values, labels):
    """Within a seed, bootstrap whole trajectories. Same resamples for both seeds."""
    result = {}
    rng = np.random.default_rng(223021)
    draws = {}
    for label in BANDS if "all" not in labels else ("all",):
        mask = labels == label
        n = int(mask.sum())
        assert n > 0
        y = values["specific"][mask]
        idx = rng.integers(n, size=(REPS, n))
        out = result[label] = {
            "n": n,
            "series": {key: x[mask].mean(0).tolist() for key, x in values.items()},
        }
        bootstrap = y[idx].mean(1)
        out["intervals"] = ci(y.mean(0), bootstrap)
        if y.shape[1] < 4:
            continue

        def changes(z):
            endpoint = z[..., 3] - z[..., 0]
            slope = z[..., :4] @ np.array([-0.3, -0.1, 0.1, 0.3])
            return np.stack((endpoint, slope, z[..., -1] - z[..., 0]), axis=-1)

        draws[label] = changes(bootstrap)
        out["change"] = ci(changes(y.mean(0)), draws[label])
    if draws:
        for neighbor in (BANDS[0], BANDS[2]):
            diff = (
                np.array(result[BANDS[1]]["change"])[:, 0]
                - np.array(result[neighbor]["change"])[:, 0]
            )
            result["edge_minus_" + neighbor] = ci(
                diff, draws[BANDS[1]] - draws[neighbor]
            )
    return result


def main(visits, full):
    assert 1 <= visits <= 12
    for line in (ROOT / "frozen.sha256").read_text().splitlines():
        h, p = line.split(maxsplit=1)
        assert sha(Path(p)) == h
    tests = cases()
    ids = [q["id"] for q in load("train")]
    difficulty = {
        r["id"]: r for r in csv.DictReader((ROOT / "difficulty/questions.csv").open())
    }
    assert set(difficulty) == set(ids)
    bands = np.array([difficulty[k]["band8"] for k in ids])
    sensitivity = np.array(
        [difficulty[k]["band4"] if difficulty[k]["band8"] else "" for k in ids]
    )
    assert [sum(bands == b) for b in BANDS] == [257, 77, 49]
    assert all(bool(bands[i]) == (len(tests[k]) == 8) for i, k in enumerate(ids))
    if full:
        assert visits == 12 and (DEST / "complete.json").exists()
        assert (ROOT / "results.json").exists()
    result = {"visits": visits, "bootstrap": REPS}
    rows = []
    data = {}
    for seed in SEEDS:
        counters = Counter()
        x = training(seed, visits, tests, counters)
        data[seed] = x
        entry = result[str(seed)] = dict(
            primary=summarize(x, bands),
            sensitivity=summarize(x, sensitivity),
            training_audit=dict(counters),
        )
        if full:
            assert counters["programs"] == 2 * 400 * 12 * 4
            for i, key in enumerate(ids):
                for j in range(visits):
                    line = [seed, key, bands[i], j + 1]
                    line += [
                        (
                            x[m][i, j]
                            if bands[i]
                            or m
                            in (
                                "preference",
                                "spare_pair",
                                "all4",
                                "timed_out",
                                "paid_pass",
                                "matched_pass",
                            )
                            else ""
                        )
                        for m in STATS
                    ]
                    rows.append(line)
            for part in ("train", "eval"):
                c = Counter()
                y = final(seed, part, tests, c)
                part_ids = [q["id"] for q in load(part)]
                labels = np.array(
                    ["all" if len(tests[k]) == 8 else "" for k in part_ids]
                )
                sel = y["specific"][labels == "all", 0]
                rng = np.random.default_rng(1225)
                idx = rng.integers(len(sel), size=(REPS, len(sel)))
                entry[part] = dict(
                    audit=dict(c),
                    eligible=len(sel),
                    specific=ci(sel.mean(), sel[idx].mean(1)),
                    preference=y["preference"].mean(),
                    all4=y["all4"].mean(),
                    spare_pair=y["spare_pair"].mean(),
                    all8=y["all8"][labels == "all"].mean(),
                )
                if part == "train":
                    entry["final_by_band"] = summarize(y, bands)
        print(
            seed,
            visits,
            [
                (
                    b,
                    np.round(
                        np.array(entry["primary"][b]["series"]["specific"]) * 100, 1
                    ).tolist(),
                )
                for b in BANDS
            ],
            flush=True,
        )
    avg = {k: (data[42][k] + data[137][k]) / 2 for k in STATS}
    result["mean"] = dict(
        primary=summarize(avg, bands), sensitivity=summarize(avg, sensitivity)
    )
    if full:
        with (DEST / "visits.csv").open("w", newline="") as out:
            w = csv.writer(out, lineterminator="\n")
            w.writerow(["seed", "id", "band8", "visit", *STATS])
            w.writerows(rows)
    save(DEST / ("results.json" if full else f"progress-{visits}.json"), result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--visits", type=int, default=12)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    main(args.visits, args.full)
