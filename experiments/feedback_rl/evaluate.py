"""Claim one frozen checkpoint at a time on a released GPU. Never score training draws."""

import fcntl
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from design import LOCAL, ROOT, SEEDS, VISITS, questions, dump
from p1 import grid, path_for
from rollout import write
from sample import sample
from slime_hidden import SlimePolicy


def jobs():
    for seed in SEEDS:
        yield seed, ROOT / str(seed) / "base", "base"
    for arm in ("trunk", "stay", "switch"):
        for seed in SEEDS:
            yield seed, ROOT / str(seed) / "p2" / arm, "p2"
    if (ROOT / "P1_PAUSED.json").exists():
        return
    for args in grid():
        yield args[0], path_for(*args), "p1"


def claim():
    for seed, folder, kind in jobs():
        if kind != "base" and not (folder / "complete.json").exists():
            continue
        target = folder / "evaluation"
        if (target / "complete.json").exists():
            continue
        if kind == "p1" and (ROOT / "P1_PAUSED.json").exists():
            return None
        # All workers share this node. Owner death releases the lock, allowing
        # another GPU to finish a partially evaluated checkpoint.
        label = "-".join(folder.relative_to(ROOT).parts)
        lock = (LOCAL / f"eval-{label}.lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            continue
        if (target / "complete.json").exists():
            lock.close()
            continue
        target.mkdir(parents=True, exist_ok=True)
        return seed, folder, kind, lock


def committed(path, batch, start):
    if not path.exists():
        return False
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    expected = [(q["id"], slot) for q in batch for slot in range(16)]
    assert [(r["id"], r["slot"]) for r in rows] == expected, path
    assert all(
        r["seed"] == start + j
        and len(r["mask"]) == 10
        and set(r["mask"]) <= set("01IET")
        for j, r in enumerate(rows)
    ), path
    return True


@torch.no_grad()
def load(policy, base, folder, kind):
    if kind == "p2":
        state = torch.load(
            folder / "model.pt", map_location="cpu", weights_only=True, mmap=True
        )
        policy.model.load_state_dict(state)
    else:
        policy.model.load_state_dict(base)
        if kind == "p1":
            obj = torch.load(
                folder / "adapter.pt", map_location="cuda", weights_only=True
            )
            assert (
                obj["step"]
                * json.loads((folder / "complete.json").read_text())["batch"]
                == 512 * VISITS
            )
            weight = policy.model.model.layers[-1].mlp.down_proj.weight
            weight.copy_(weight.float() + obj["b"] @ obj["a"])
    policy.sync()


def check_batch(worker, rows, target):
    req = [{k: r[k] for k in ("id", "response", "stopped")} for r in rows]
    worker.stdin.write(json.dumps(req) + "\n")
    worker.stdin.flush()
    masks = json.loads(worker.stdout.readline())
    for r, m in zip(rows, masks, strict=True):
        r["mask"] = m
        r["length"] = len(r.pop("tokens"))
    write(target, rows)


def main(gpu):
    torch.cuda.set_device(0)
    policy = SlimePolicy(0, 16)
    base = {k: v.cpu() for k, v in policy.model.state_dict().items()}
    worker = subprocess.Popen(
        [os.environ["JUDGE_PY"], str(Path(__file__).with_name("replay.py"))],
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    assert worker.stdout.readline().strip() == "READY"
    while (job := claim()) is not None:
        seed, folder, kind, lock = job
        target = folder / "evaluation"
        start = time.time()
        progress = target / "progress.json"
        prior = json.loads(progress.read_text())["seconds"] if progress.exists() else 0
        print("EVALUATING", folder)
        load(policy, base, folder, kind)
        total = 0
        with ThreadPoolExecutor(1) as ex:
            last = None
            for split, offset in (("eval", 0), ("train", 10000)):
                data = list(questions(split).values())
                for i in range(0, len(data), 32):
                    batch = data[i : i + 32]
                    origin = seed * 1000000 + 500000 + offset + i * 16
                    path = target / f"{split}-{i}.jsonl"
                    if committed(path, batch, origin):
                        total += len(batch) * 16
                        continue
                    rows = sample(policy, batch, 16, origin)
                    if last:
                        last.result()
                    last = ex.submit(check_batch, worker, rows, path)
                    total += len(rows)
                    dump(
                        target / "progress.json",
                        dict(
                            gpu=gpu,
                            generated=total,
                            seconds=prior + time.time() - start,
                        ),
                    )
            if last:
                last.result()
        assert total == 605 * 16
        dump(
            target / "complete.json",
            dict(gpu=gpu, generated=total, seconds=prior + time.time() - start),
        )
        lock.close()
    worker.stdin.close()
    assert worker.wait(timeout=60) == 0
    print("EVALUATION QUEUE DRAINED", gpu)


if __name__ == "__main__":
    main(int(sys.argv[1]))
