"""Amortize isolated network creation while retaining a fresh restricted process per test."""

import ctypes
import importlib.util
import json
import os
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from data import OUT, read, save, tasks
import judge
import sandbox


def private_runner(folder):
    before = os.readlink("/proc/self/ns/net")
    if ctypes.CDLL(None).unshare(0x40000000) != 0:
        raise RuntimeError("netns")
    private = os.readlink("/proc/self/ns/net")
    if private == before or len(Path("/proc/net/dev").read_text().splitlines()) != 3:
        raise RuntimeError("unexpected network state")
    source = Path(sandbox.__file__)
    tmp = Path(folder)
    check = tmp / "sandbox.py"
    check.write_bytes(source.read_bytes())
    original = source.with_name("isolated.py").read_text()
    old = "if lib.unshare(0x40000000) != 0:"
    assert original.count(old) == 1
    # The child has no inherited credentials or sockets. Fail closed on a namespace mismatch.
    new = f'if os.readlink("/proc/self/ns/net") != {private!r}:'
    (tmp / "isolated.py").write_text(original.replace(old, new))
    spec = importlib.util.spec_from_file_location("private_sandbox", check)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.check("print(13)", ("", "13")) == "pass"
    assert mod.check("import socket; socket.socket()", ("", "")) == "runtime"
    return mod.check


if __name__ == "__main__":
    cases = {q["id"]: q["tests"] for q in tasks()}
    mode = OUT / "hidden200"
    dest = OUT / "replay-hidden200"
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        judge.check = private_runner(tmp)
        with ThreadPoolExecutor(16) as ex:
            todo = {(r, i) for r in range(8) for i in range(0, 57, 8)}
            start = time.time()
            while todo:
                if time.time() - start > 1800:
                    raise TimeoutError()
                for r, i in sorted(todo, key=lambda k: (k[1], k[0])):
                    f = mode / f"gen-{r}-{i}.jsonl"
                    if not f.exists():
                        continue
                    path = dest / f"judge-{r}-{i}.json"
                    if not path.exists():
                        rows = read(f)
                        result = list(
                            ex.map(lambda x: judge.classify(cases[x["id"]], x, 2), rows)
                        )
                        save(path, result)
                    old = mode / path.name
                    agreement = "new"
                    if old.exists():
                        pairs = zip(
                            json.loads(path.read_text()),
                            json.loads(old.read_text()),
                            strict=True,
                        )
                        agreement = str(
                            Counter(
                                (x["label"], y["label"]) for x, y in pairs if x != y
                            )
                        )
                    print(r, i, agreement, round(time.time() - start, 1), flush=True)
                    todo.remove((r, i))
                if todo:
                    time.sleep(2)
            save(dest / "complete.json", dict(seconds=time.time() - start))
