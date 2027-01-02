"""Identical on-policy draws and paid queries across arms at their shared starting state."""

import copy
import time
from decide import decide
from online import service, strip, validate, batch
from study import (
    ARMS,
    BATCH,
    DRAWS,
    FIRST,
    PLAN,
    RUN,
    SEEDS,
    file,
    parent,
    read,
    sha,
    verify,
    write,
)


def prepare():
    plan = verify()
    pool = file("train-prompts.json")
    with service("paid") as judge:
        for seed in SEEDS:
            path = parent.RUN / str(seed) / "rotate" / f"batch-{FIRST}.json"
            assert sha(path) == plan["first_batches"][str(seed)]
            source = read(path)
            assert source["plan"] == plan["parent_sha"] and source["step"] == FIRST
            qs = [
                pool[x]
                for x in file(f"order-{seed}.json")[(FIRST - 1) * BATCH : FIRST * BATCH]
            ]
            raw = [
                {
                    k: r[k]
                    for k in ("id", "slot", "seed", "tokens", "response", "stopped")
                }
                for r in source["rows"]
            ]
            validate(raw, qs, DRAWS, seed * 1000000 + 128 * FIRST)
            cache = RUN / f"prefix-{seed}.json"
            if not cache.exists():
                t = time.monotonic()
                d = judge(
                    dict(
                        arm="group8",
                        seed=seed,
                        step=FIRST,
                        target=None,
                        rows=strip(raw),
                    )
                )
                write(
                    cache,
                    dict(decision=d, seconds=time.monotonic() - t, plan=sha(PLAN)),
                    frozen=True,
                )
            cached = read(cache)
            assert cached["plan"] == sha(PLAN)
            d = cached["decision"]
            for arm in ARMS:
                folder = RUN / str(seed) / arm
                folder.mkdir(exist_ok=True, parents=True)
                trail = iter(d["trail"])

                def query(i, j):
                    ri, rj, ok = next(trail)
                    assert (ri, rj) == (i, j + 1)
                    return ok

                out = decide(arm, seed, FIRST, query)
                assert next(trail, None) is None
                out.update(status=d["status"], valid=d["valid"])
                if arm == "group8":
                    assert out == d
                rows = copy.deepcopy(raw)
                for row, v, adv in zip(
                    rows, out.pop("valid"), out.pop("adv"), strict=True
                ):
                    row.update(valid=v, adv=adv, size=DRAWS)
                data = dict(
                    seed=seed,
                    arm=arm,
                    step=FIRST,
                    plan=sha(PLAN),
                    rows=rows,
                    decision=out,
                    sample_seconds=source["sample_seconds"],
                    judge_seconds=cached["seconds"],
                    common_first_batch=True,
                )
                dest = folder / f"batch-{FIRST}.json"
                write(dest, data, frozen=True)
                assert (
                    batch(None, None, seed, arm, FIRST, qs, dest, None, sha(PLAN))
                    == data
                )
                print(
                    "first batch checked",
                    seed,
                    arm,
                    out["groups"],
                    sum(r["adv"] != 0 for r in rows),
                    flush=True,
                )


if __name__ == "__main__":
    prepare()
