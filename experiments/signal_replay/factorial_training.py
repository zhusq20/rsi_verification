"""Independent reconstruction of the four post-reset scoring policies."""

import argparse
from collections import Counter
import hashlib
import itertools
import json
import statistics
import math

from diagnostics import write_csv
from factorial import CELLS, NEW, MANIFEST, DEST, observations, verify
from freeze import OUT, PLAN, SEED, batch, load
from monitor import terminal
from paid_worker import extract
from selection import BOTH, FIRST, LAST, groups, read, records, save, sha, validate


def short_hash(a):
    return hashlib.sha256(json.dumps(a, sort_keys=True).encode()).hexdigest()


def batch_check(cell, step, pool, schedule, bank):
    meta = read(OUT / cell / f"step-{step}.json")
    path = OUT / cell / f"batch-{step}.jsonl"
    assert meta["batch_sha"] == sha(path) and (meta["arm"], meta["step"]) == (
        cell,
        step,
    )
    rows = records(path)
    validate(rows, batch(schedule, step), SEED, step)
    if step == FIRST:
        assert observations(rows) == observations(records(OUT / "shared-301.jsonl"))
    expected = Counter()
    misc = Counter()
    for k, g in groups(rows):
        p = [int(z["tests"][0] == "pass") for z in g]
        b = [int(z["tests"] == BOTH) for z in g]
        v = (
            b
            if cell == "S" or (cell == "U" and all(p)) or (cell == "M" and not all(p))
            else p
        )
        sd = statistics.stdev(v)
        mu = statistics.mean(v)
        compare = [(y - mu) / (sd + 1e-6) for y in v]
        assert all(
            math.isclose(z["adv"], delta, abs_tol=1e-10)
            and z["reward"] == val
            and z["valid"] == ("invalid" not in z["tests"])
            and z["size"] == 4
            for z, delta, val in zip(g, compare, v, strict=True)
        )
        full = all(p)
        available = full and len(set(b)) == 2
        failure = full and not any(b)
        active = len(set(v)) == 2
        expected.update(
            shown=sum(p),
            both=sum(b),
            active=int(active),
            all_shown=int(full),
            all_zero=int(not any(b)),
            recoverable=int(available),
            stalled=int(failure),
            all_both=int(all(b)),
        )
        misc.update(
            active_full=int(full and active),
            active_other=int(not full and active),
            zero_reward=int(not any(v)),
            covered=int(failure and k in bank),
            literal=sum(
                t
                and not u
                and terminal(extract(q)) == pool[k[0]]["pair"][k[1]][1].split()
                for t, u, q in zip(p, b, g, strict=True)
            ),
        )
        if failure:
            assert not any(compare)
    assert dict(expected) == meta["groups"]
    assert misc["active_full"] + misc["active_other"] == expected["active"]
    assert misc["active_full"] == (expected["recoverable"] if cell in "US" else 0)
    replay = meta["replay"]
    assert not replay["selected"] and not replay["hits"] and not replay["tokens"]
    assert (
        replay["covered"] == misc["covered"]
        and replay["triggered"] == expected["stalled"]
    )
    update = meta["update"]
    assert update["active"] == expected["active"] * 4 and update["updated"] == bool(
        expected["active"]
    )
    assert (
        not update["replay_nll"]
        and math.isfinite(update["norm"])
        and update["norm"] >= 0
    )
    assert meta["invalid"] == sum(not z["valid"] for z in rows)
    assert meta["truncated"] == sum(not z["stopped"] for z in rows)
    assert meta["tokens"] == sum(len(z["tokens"]) for z in rows)
    return dict(
        model=cell,
        step=step,
        **expected,
        **misc,
        tokens=meta["tokens"],
        invalid=meta["invalid"],
        cutoff=meta["truncated"],
        grad_norm=update["norm"],
        updated=int(update["updated"]),
        clipped=int(update["norm"] > 1),
        seconds=meta["seconds"],
        sampling_grading=meta["generate_grade"],
        batch=meta["batch_sha"],
        generated=short_hash([z["tokens"] for z in rows]),
        tests=short_hash([z["tests"] for z in rows]),
        advantages=short_hash([z["adv"] for z in rows]),
    )


def run(arms, complete):
    if SEED == 42:
        manifest = verify()
        destination, metadata = DEST, MANIFEST
    else:
        from score_replicate import DEST as where, verify_shared

        manifest = verify_shared()
        destination, metadata = where, PLAN
    _, pool, schedule, bank = load()
    assert set(arms) <= set(CELLS)
    results = []
    sums = []
    hashes = {}
    for arm in arms:
        root = OUT / arm
        if complete:
            assert read(root / "complete.json")["step"] == LAST
        if not (root / "progress.json").is_file():
            continue
        if arm in NEW:
            assert read(root / "factorial.json") == manifest
        start = read(root / f"start-{FIRST}.json")
        assert start["source_raw_sha"] == manifest["source"] and start["step"] == 300
        assert start["plan_sha"] == sha(PLAN) and start["optimizer_states"] == 0
        end = read(root / "progress.json")["step"]
        if complete:
            meta = root / f"model-{LAST}.json"
            assert end == LAST
            assert read(root / f"verified-{LAST}.json") == dict(
                step=LAST, arm=arm, meta=sha(meta)
            )
            assert read(meta)["packed"] == sha(root / f"model-{LAST}.zst")
            hashes[arm] = read(meta)["raw"]
        rows = [
            batch_check(arm, s, pool, schedule, bank) for s in range(FIRST, end + 1)
        ]
        results.extend(rows)
        summed = {
            k: sum(z[k] for z in rows)
            for k, v in rows[0].items()
            if isinstance(v, (int, float)) and k != "step"
        }
        summed["mean_norm"] = summed.pop("grad_norm") / len(rows)
        sums.append(dict(model=arm, steps=len(rows), **summed))
        print(sums[-1], flush=True)
    if not complete:
        return
    assert set(arms) == set(CELLS)
    first = []
    for a, b in itertools.combinations(arms, 2):
        data = {m: [r for r in results if r["model"] == m] for m in [a, b]}
        row = dict(left=a, right=b)
        for k in ["generated", "tests", "advantages", "grad_norm"]:
            row[k] = next(
                (
                    x["step"]
                    for x, y in zip(data[a], data[b], strict=True)
                    if x[k] != y[k]
                ),
                "",
            )
        assert row["generated"] != FIRST and row["tests"] != FIRST
        first.append(row)
    for name, z in (
        ("training", results),
        ("training-summary", sums),
        ("first-divergence", first),
    ):
        write_csv(destination / f"{name}.csv", z, freeze=True)
    save(
        destination / "training.json",
        dict(
            manifest=sha(metadata),
            models=hashes,
            batches=len(results),
            responses=128 * len(results),
            training=sha(destination / "training.csv"),
        ),
        freeze=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arms", default="WUMS")
    p.add_argument("--progress", action="store_true")
    a = p.parse_args()
    run(a.arms, not a.progress)
