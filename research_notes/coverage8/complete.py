"""Offline only. Fill missing test prefixes with the original isolated runner.

For each arm/step, keep all logged test outcomes. Only run the rest of that
answer's seeded permutation through first failure, and audit complete winners.
Do not give off-policy scores or audit outcomes to the online policy.
"""

import hashlib
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import orjson
from batch_judge import private_runner
from paid_worker import extract
from experiments.hidden_confirm.decide import permutations
from experiments.hidden_confirm.verifier import STATUS
from study import RUN, PLAN, file, read, sha, verify, write

CACHE = RUN.with_name("coverage8-offline-01")


def load_batch(seed, step, arm, plan, ids):
    src = RUN / str(seed) / arm
    raw = (src / f"batch-{step}.json").read_bytes()
    meta = read(src / f"step-{step}.json")
    assert hashlib.sha256(raw).hexdigest() == meta["batch_sha"]
    data = orjson.loads(raw)
    for d in [meta, data]:
        assert (d["plan"], d["seed"], d["step"], d["arm"]) == (plan, seed, step, arm)
    audit = read(src / f"audit-{step}.json")
    assert len(audit) == meta["positive"]
    checks = [[] for _ in range(128)]
    dec = data["decision"]
    assert len(dec["trail"]) == len(dec["status"]) == meta["calls"] <= 128
    for (idx, k, ok), v in zip(dec["trail"], dec["status"], strict=True):
        assert ok == (v == "1")
        checks[idx].append((k - 1, v))
    _, tests, _ = permutations(seed, step)
    out = []
    it = iter(audit)
    for idx, row in enumerate(data["rows"]):
        q = ids[idx // 4]
        assert (row["id"], row["slot"]) == (q, idx % 4)
        order = tests[idx // 4]
        seq = checks[idx]
        assert [k for k, v in seq] == order[: len(seq)]
        prefix = "".join(v for k, v in seq)
        assert set(prefix[:-1]) <= set("1")
        extra = next(it) if row["adv"] > 0 else ""
        if extra:
            assert prefix == "1" * 8
        out.append((q, order, prefix, extra, row))
    assert len(out) == 128 and next(it, None) is None
    return dict(step=step, source=meta["batch_sha"], ids=ids, calls=meta["calls"]), out


def main(seed, arm, workers):
    verify()
    assert seed in (42, 137) and arm in ("group8", "pair8")
    plan = sha(PLAN)
    paid, audit = file("paid.json"), file("audit.json")
    assert all(len(t) == 8 for t in paid.values()) and all(
        len(t) == 2 for t in audit.values()
    )
    order = file(f"order-{seed}.json")
    dest = CACHE / str(seed) / arm
    dest.mkdir(exist_ok=True, parents=True)
    write(
        dest / "plan.json",
        dict(parent=plan, script=sha(Path(__file__)), seed=seed, arm=arm),
        frozen=True,
    )
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(workers) as pool:
        judge = private_runner(tmp)

        def complete(args):
            q, tests, seen, held, r = args
            seq = seen
            code = None
            n = 0
            if "1" * len(seq) == seq and (len(seq) < 8 or not held):
                code = extract(r)
                assert bool(code) == r["valid"]
                for k in tests[len(seq) :]:
                    if code:
                        status = STATUS[judge(code, paid[q][k])]
                        n += 1
                    else:
                        status = "I"
                    seq += status
                    if status != "1":
                        break
            assert 1 <= len(seq) <= 8 and set(seq[:-1]) <= set("1")
            if seq == "11111111" and not held:
                assert code
                held = "".join(STATUS[judge(code, t)] for t in audit[q])
            assert bool(held) == (seq == "11111111")
            # Fixed-answer audit cache. The selector can only access a Boolean callback.
            return [
                seq,
                held,
                r["adv"],
                len(seen),
                len(r["tokens"]),
                int(r["stopped"]),
                n,
                int(bool(held) and r["adv"] <= 0),
            ]

        for start in range(1, 801, 16):
            path = dest / f"block-{start:03}.json"
            if path.exists():
                continue
            steps = list(range(start, start + 16))

            def get(i):
                return load_batch(seed, i, arm, plan, order[(i - 1) * 32 : i * 32])

            records = list(pool.map(get, steps))
            todo = [pool.submit(complete, x) for rec, batch in records for x in batch]
            block = []
            for b, (rec, _) in enumerate(records):
                rec["rows"] = [f.result() for f in todo[128 * b : 128 * (b + 1)]]
                block.append(rec)
            write(path, block)
            print(
                time.ctime(),
                seed,
                arm,
                start + 15,
                "seconds",
                round(time.monotonic() - started, 1),
                flush=True,
            )


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
