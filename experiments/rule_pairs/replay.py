"""CPU-only shadow test after each completed update. No training inputs written."""

import json
import time
from design import OUT, ARMS, STEPS, readfile
from sandbox import grade_programs


def replay(pool, arm, step):
    root = OUT / arm
    folder = root / "audit"
    folder.mkdir(exist_ok=True)
    dest = folder / f"step-{step}.json"
    if (
        dest.exists()
        and dest.stat().st_mtime > (root / f"step-{step}.json").stat().st_mtime
    ):
        return
    rows = [
        r for rank in range(4) for r in readfile(root / f"paid-{step}-{rank}.jsonl")
    ]
    assert len(rows) == 128
    qs = [
        dict(id=r["id"], examples=[pool[r["id"]]["pair"][1 - r["pay"]]], hidden=[])
        for r in rows[::4]
    ]
    assert len({q["id"] for q in qs}) == 32
    grade_programs(qs, rows)
    other = [r["tests"][0] if r["valid"] else "invalid" for r in rows]
    only = [r for r in rows if r["reward"] and not r["T"]]
    summary = dict(
        step=step,
        arm=arm,
        all_equal_groups=sum(r["adv"] == 0 for r in rows[::4]),
        paid_only=len(only),
        paid_only_positive=sum(r["adv"] > 0 for r in only),
        other_in_paid_row_order=other,
    )
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary))
    tmp.replace(dest)
    print(arm, step, len(only), summary["paid_only_positive"])


if __name__ == "__main__":
    pool = {q["id"]: q for q in readfile(OUT / "train.jsonl")}
    for i in range(1, STEPS + 1):
        for arm in ARMS:
            while not (OUT / arm / f"step-{i}.json").exists():
                time.sleep(5)
            replay(pool, arm, i)
