"""Verify each new weight archive on CPU without occupying a GPU slot."""

import time
from game import ARMS, CHECKS, OUT, read, save, digest
from weights import restore, path


def main():
    todo = [(a, t) for t in CHECKS for a in ARMS if t != 96 or a not in "PR"]
    verified = {}
    while todo:
        for a, t in todo.copy():
            file = OUT / a / f"model-{t}.json"
            if not file.exists():
                continue
            meta = read(file)
            assert meta["arm"] == a and meta["step"] == t
            if path(a, t).exists():
                assert digest(path(a, t)) == meta["sha"]
            restore(a, t, check_only=True)
            verified[f"{a}-{t}"] = meta["raw"]
            print(time.ctime(), a, t, meta["raw"], flush=True)
            todo.remove((a, t))
        if todo:
            time.sleep(30)
    save(OUT / "archives.json", verified)


if __name__ == "__main__":
    main()
