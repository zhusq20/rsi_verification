"""One-time handoff for an already running serial P2 study.

The original P2 workers retain the stay arms. Their exclusive mkdir prevents
them from entering switch again when it was claimed by a parallel worker.
"""

import os
import subprocess
import time
from pathlib import Path

from after import running
from design import LOCAL, ROOT, SEEDS, MID, LAST

HERE = Path(__file__).resolve().parent


def alive(name):
    path = ROOT / f"{name}.pid"
    return path.exists() and running(int(path.read_text()))


def launch(name, devices, args):
    with (ROOT / f"{name}.log").open("a") as log:
        print("P2 priority", time.ctime(), devices, args, file=log, flush=True)
        proc = subprocess.Popen(
            [os.environ["SLIME_PY"], *args],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=devices),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    (ROOT / f"{name}.pid").write_text(str(proc.pid))
    print("Launched", name, proc.pid, devices, flush=True)


def schedule(gpus, alerts, read, tail):
    cards = {g["gpu"]: g for g in gpus}
    if set(cards) != set(range(8)):
        return
    pause = read(ROOT / "P1_PAUSED.json")
    if not any(alive(f"p1-{i}") for i in range(4)):
        # Only remove empty reservation directories made during the handoff.
        for rel in pause["held"]:
            path = ROOT / rel
            if path.parent in [ROOT / str(s) / "p1" for s in SEEDS] and path.is_dir():
                path.rmdir()

    def free(i):
        return not alive(f"eval-{i}") and cards[i]["MiB"] < 200

    for j, seed in enumerate(SEEDS):
        p2 = ROOT / str(seed) / "p2"
        label = f"switch-{seed}"
        pair = [2 * j, 2 * j + 1]
        trunk = p2 / "trunk" / "complete.json"
        stay = p2 / "stay" / "complete.json"
        switch = p2 / "switch" / "complete.json"
        if not alive(f"p2-{seed}") and not stay.exists():
            alerts.append(f"p2-{seed} exited before stay completed")
        if (ROOT / f"{label}.pid").exists():
            if not alive(label) and not switch.exists():
                alerts.append(f"{label} exited before completion")
        elif (
            trunk.exists()
            and not stay.exists()
            and not switch.parent.exists()
            and all(not alive(f"p1-{i}") and free(i) for i in pair)
        ):
            meta = read(trunk)
            if not (
                meta["step"] == MID
                and meta["seed"] == seed
                and meta["arm"] == "trunk"
                and (LOCAL / f"{seed}-trunk.pt").exists()
            ):
                alerts.append(f"invalid trunk {seed}")
                continue
            launch(
                label,
                ",".join(map(str, pair)),
                [
                    "-m",
                    "torch.distributed.run",
                    "--master_addr=127.0.0.1",
                    f"--master_port={30000 + seed}",
                    "--nproc_per_node=2",
                    str(HERE / "p2.py"),
                    str(seed),
                    "--switch-only",
                ],
            )

        for i in pair + [x + 4 for x in pair]:
            early = i < 4
            trainer = (
                f"p1-{i}"
                if early and alive(f"p1-{i}")
                else label
                if early
                else f"p2-{seed}"
            )
            ev = f"eval-{i}"
            if alive(trainer):
                cards[i]["phase"] = trainer
                continue
            if early and "TRAINING QUEUE DRAINED" not in tail(f"p1-{i}"):
                alerts.append(f"p1-{i} exited before group completed")
            if alive(ev):
                cards[i]["phase"] = "evaluation"
                continue
            cards[i]["phase"] = "waiting"
            # Each released pair can score two checkpoints. At the end there
            # are at most six pending jobs, including the two trunk models.
            endpoint = switch if early else stay
            if (
                early
                and not trunk.exists()
                and free(i)
                and "EVALUATION QUEUE DRAINED" not in tail(ev)
            ):
                marker = ROOT / f"{ev}.initial-retries"
                attempts = int(marker.read_text()) if marker.exists() else 0
                if attempts < 2:
                    launch(ev, str(i), [str(HERE / "evaluate.py"), str(i)])
                    marker.write_text(str(attempts + 1))
                else:
                    alerts.append(f"{ev} initial evaluation failed")
            if not endpoint.exists() or not free(i):
                continue
            if read(endpoint)["step"] != LAST:
                alerts.append(f"invalid endpoint {endpoint}")
                continue
            marker = ROOT / f"{ev}.final"
            if marker.exists():
                if "EVALUATION QUEUE DRAINED" in tail(ev).split("P2 priority")[-1]:
                    cards[i]["phase"] = "released"
                    continue
                if int(marker.read_text()) >= 3:
                    alerts.append(f"{ev} failed repeatedly")
                    continue
            attempts = int(marker.read_text()) if marker.exists() else 0
            launch(ev, str(i), [str(HERE / "evaluate.py"), str(i)])
            marker.write_text(str(attempts + 1))
            cards[i]["phase"] = "evaluation"
