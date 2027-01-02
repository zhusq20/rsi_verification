"""Fill completed batches while the serial verifier is on an earlier arm. It still verifies and merges all raw results."""

import os, sys, time, subprocess
from late_rx import LATE, EXTRA, core
from evaluate import grade_rows
from selection import jsonl, records


def main(arm):
    assert arm in LATE[1:]
    prev = EXTRA / LATE[LATE.index(arm) - 1] / "summary.json"
    root = EXTRA / arm
    by = {q["id"]: q for q in core.data(True)}
    with subprocess.Popen(
        ["/opt/conda/bin/python", "-B", core.__file__, "judge"],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as judge:
        assert judge.stdout.readline().strip() == "READY"
        while not prev.exists():
            ready = (root / "done.json").exists()
            for f in sorted(root.glob("batch-*.jsonl")):
                path = f.with_name(f.name.replace("batch-", "grade-"))
                if path.exists() or prev.exists():
                    continue
                z = records(f)
                grade_rows([by[r["id"]] for r in z], z, judge)
                if not prev.exists() and not path.exists():
                    jsonl(path, z)
            if ready:
                break
            time.sleep(3)
        judge.stdin.close()
        assert judge.wait(timeout=60) == 0
    print(arm, "pregrade finished")


if __name__ == "__main__":
    main(sys.argv[1])
