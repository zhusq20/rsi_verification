"""Keep the original trainer, checkpoint and dev logic. Only the batch budget changes."""

import sys
import time
from experiments.hidden_confirm import online as engine
from experiments.hidden_confirm.online import service as service, strip, validate
from study import DRAWS, FIRST, MAX_CHECKS, RUN, read, write


def batch(policy, judge, seed, arm, step, qs, path, target, plan_hash):
    from analyze import check_batch

    start = seed * 1000000 + 128 * step
    if path.exists():
        data = read(path)
        assert (data["seed"], data["arm"], data["step"], data["plan"]) == (
            seed,
            arm,
            step,
            plan_hash,
        )
        validate(data["rows"], qs, DRAWS, start)
        assert (
            data["decision"]["target"] == target
            and data["decision"]["calls"] == MAX_CHECKS
        )
        check_batch(
            data,
            dict(
                groups=data["decision"]["groups"],
                calls=MAX_CHECKS,
                positive=data["decision"]["groups"],
                update=dict(active=2 * data["decision"]["groups"]),
                seed=seed,
                arm=arm,
                step=step,
                plan=plan_hash,
            ),
        )
        return data
    assert step > FIRST, "prepare shared first batch before training"
    from sample import sample

    t = time.monotonic()
    rows = sample(policy, qs, DRAWS, start)
    validate(rows, qs, DRAWS, start)
    t1 = time.monotonic()
    d = judge(dict(arm=arm, seed=seed, step=step, target=target, rows=strip(rows)))
    assert d["calls"] == len(d["trail"]) == MAX_CHECKS
    for r, adv, valid in zip(rows, d.pop("adv"), d.pop("valid"), strict=True):
        r.update(adv=adv, size=DRAWS, valid=valid)
    data = dict(
        seed=seed,
        arm=arm,
        step=step,
        plan=plan_hash,
        rows=rows,
        decision=d,
        sample_seconds=t1 - t,
        judge_seconds=time.monotonic() - t1,
    )
    write(path, data)
    return data


if __name__ == "__main__":
    assert engine.RUN == RUN and engine.FIRST == FIRST
    engine.batch = batch
    engine.run(int(sys.argv[1]), sys.argv[2])
