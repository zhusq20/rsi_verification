"""Recheck completed evaluations using only CPU workers in the restricted grader."""

import sys
import time

from protocol import read, save, sha
from replay import regrade
from replicate_bd import jobs, QUEUE, ARCHIVE


def main(watch):
    path = QUEUE / "replay.json"
    prior = read(path) if path.exists() else {}
    targets = {
        key: target
        for key, _, _, script, _, target in jobs()
        if script != "continue_rl.py"
    }
    while True:
        for key, target in targets.items():
            if not target.is_file():
                continue
            if key in prior:
                assert prior[key]["summary_sha"] == sha(target)
                continue
            result = regrade(target.parent, fresh=key.endswith("-fresh"))
            prior[key] = dict(summary_sha=sha(target), **result)
            save(path, prior)
            print(time.ctime(), key, result["evaluation_counts"], flush=True)
        if targets.keys() == prior.keys():
            save(ARCHIVE / "replay.json", prior)
            return
        if not watch:
            return
        if time.time() - (QUEUE / "status.json").stat().st_mtime > 900:
            raise RuntimeError("Check the GPU queue before continuing.")
        time.sleep(30)


if __name__ == "__main__":
    main("--watch" in sys.argv)
