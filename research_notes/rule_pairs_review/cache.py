from blind import root, read
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json

base = Path("/tmp/paired-training-cache")


def cache(args):
    arm, s = args
    path = base / arm / f"{s}.json"
    src = root / arm
    rows = [r for rank in range(4) for r in read(src / f"paid-{s}-{rank}.jsonl")]
    audit = json.loads((src / "audit" / f"step-{s}.json").read_text())
    info = json.loads((src / f"step-{s}.json").read_text())
    assert len(rows) == len(audit["other_in_paid_row_order"]) == 128
    for r in rows:
        r["length"] = len(r.pop("tokens"))
    path.write_text(json.dumps([rows, audit, info]))


if __name__ == "__main__":
    arms = ["matched", "independent"]
    for a in arms:
        (base / a).mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(14) as ex:
        list(ex.map(cache, [(a, s) for s in range(1, 401) for a in arms]))
