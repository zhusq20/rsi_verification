"""One paid test per task in a training process, otherwise isolated evaluation only."""

import json
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from experiments.hidden_confirm.verifier import private_runner, score_masks
from measure import advantage
from study import file


def grade(req, pool, check, ex):
    rows = req["rows"]
    assert len(rows) == 128 and req["arm"] == "rotate" and req["target"] is None
    assert len({r["id"] for r in rows}) == 32
    assert all(rows[i // 4 * 4]["id"] == row["id"] for i, row in enumerate(rows))
    status = "".join(score_masks(rows, pool, check, ex))
    adv, groups = advantage(status)
    return dict(
        adv=adv,
        groups=groups,
        available=groups,
        calls=128,
        trail=[[i, 1, c == "1"] for i, c in enumerate(status)],
        valid=[c != "I" for c in status],
        status=status,
        side=os.environ["RESISTANCE_SIDE"],
        deficit=0,
        target=None,
    )


def main(mode):
    if mode == "paid":
        side = os.environ["RESISTANCE_SIDE"]
        assert side in ("A", "B")
        pool = file(f"only-{side}.json")
        assert all(len(x) == 1 for x in pool.values())
    else:
        assert mode in ("panel", "dev")
        pool = file(mode + ".json")
        assert all(len(x) == 10 for x in pool.values())
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as ex:
        check = private_runner(tmp)
        print("READY", flush=True)
        for line in sys.stdin:
            req = json.loads(line)
            reply = (
                grade(req, pool, check, ex)
                if mode == "paid"
                else score_masks(req, pool, check, ex)
            )
            print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
