"""Supplementary same-backend check. Keep every initial comparison unmodified."""

import os
from pathlib import Path
import subprocess
import sys
import time

import spare
from panel import ARMS, read, write, sha
from generate42 import BLOCK


def overlay(root):
    dst = root / "gpu-only"
    dst.mkdir(exist_ok=True)
    plan = read(root / "plan.json")
    for name in ["plan.json", *plan["data"]]:
        if not (dst / name).exists():
            (dst / name).symlink_to(Path("..") / name)
        assert sha(dst / name) == sha(root / name)
    rerun = []
    for i in range(0, plan["n"], BLOCK):
        scores = [root / f"score-{i:04d}-{a}.json" for a in ARMS]
        device = {read(p)["device"] for p in scores}
        if device == {"cpu"}:
            rerun.extend(range(i, min(i + BLOCK, plan["n"])))
            continue
        assert device == {"gpu"}
        for s in scores:
            for name in (s.name, s.name.removeprefix("score-")):
                if not (dst / name).exists():
                    (dst / name).symlink_to(Path("..") / name)
    write(
        dst / "scope.json",
        dict(
            original=sha(root / "summary.json"),
            indices=rerun,
            rule="After the initial mixed-backend comparison, regenerate all and only CPU blocks with the original GPU engine. Keep both estimates separate.",
        ),
        frozen=True,
    )
    print(time.ctime(), root.name, "GPU recheck", len(rerun), flush=True)
    return dst


if __name__ == "__main__":
    assert os.environ.get("GPU_ONLY") == "1"
    roots = [spare.MAIN, spare.DEST]
    assert all((r / "RESULTS_zh.md").exists() for r in roots)
    spare.MAIN, spare.DEST = map(overlay, roots)
    jobs = []
    for k, root in [("primary", spare.MAIN), ("extension", spare.DEST)]:
        if not (root / "RESULTS_zh.md").exists():
            with (root / "grade.log").open("a") as log:
                jobs.append(
                    subprocess.Popen(
                        [sys.executable, "-B", "-u", "-m", "grade42"],
                        env=dict(os.environ, INDEPENDENT_PANEL=k),
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
    spare.queue()
    assert all(p.wait() == 0 for p in jobs)
    print(time.ctime(), "all GPU replication complete", flush=True)
