"""How many of GRPO's training questions actually received a ten-test winner?"""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import tempfile
import hashlib
import orjson
from batch_judge import private_runner
from paid_worker import extract
from experiments.hidden_confirm.decide import permutations
from study import verify, file, ref, read, write
from .complete import CACHE


def old(seed, pool, judge, tests, plan):
    src = ref(seed, "rotate")

    def batch(i):
        raw = (src / f"batch-{i}.json").read_bytes()
        assert (
            hashlib.sha256(raw).hexdigest() == read(src / f"step-{i}.json")["batch_sha"]
        )
        d = orjson.loads(raw)
        assert (d["seed"], d["step"], d["arm"], d["plan"]) == (seed, i, "rotate", plan)
        _, perm, _ = permutations(seed, i)
        trail = d["decision"]["trail"]
        assert len(trail) == 128
        winners = [(j, r) for j, r in enumerate(d["rows"]) if r["adv"] > 0]
        audits = read(src / f"audit-{i}.json")
        rows = []
        for (j, r), m in zip(winners, audits, strict=True):
            order = perm[j // 4]
            assert trail[j] == [j, order[0] + 1, True]
            rows.append((r["id"], m, i, j, order[1:], r))
        return rows

    byq = defaultdict(list)
    for rows in pool.map(batch, range(1, 801)):
        for q, m, i, j, order, row in rows:
            byq[q].append((m, i, j, order, row))
    ref_data = read(src / "result.json")["train"]
    assert len(byq) == ref_data["covered"]
    assert sum(map(len, byq.values())) == ref_data["positive"]
    assert sum("0" in r[0] for v in byq.values() for r in v) == ref_data["wrong"]

    def strict(q):
        calls = 0
        for m, i, j, order, row in byq[q]:
            if m != "11":
                continue
            code = extract(row)
            assert code and len(order) == 7
            for k in order:
                calls += 1
                if judge(code, tests[q][k]) != "pass":
                    break
            else:
                return (q, dict(winner=[i, j], calls=calls))
        return (q, dict(winner=None, calls=calls))

    d = dict(pool.map(strict, sorted(byq)))
    out = dict(
        seed=seed,
        plan=plan,
        covered=len(byq),
        audit_ok=sum(any(r[0] == "11" for r in v) for v in byq.values()),
        strict=sum(bool(r["winner"]) for r in d.values()),
        calls=sum(r["calls"] for r in d.values()),
        records=d,
    )
    print({k: v for k, v in out.items() if k != "records"}, flush=True)
    write(CACHE / str(seed) / "rotate.json", out)


if __name__ == "__main__":
    base = verify()
    tests = file("paid.json")
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(8) as pool:
        judge = private_runner(tmp)
        for seed in [42, 137]:
            old(seed, pool, judge, tests, base["parent_sha"])
