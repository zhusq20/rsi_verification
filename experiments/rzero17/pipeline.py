"""Three R-Zero generations. Persist all inputs to the next generation and offline evaluations."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

FAST = Path(os.environ["STORAGE_PATH"])
BASE = Path(os.environ["BASE"])
ARC = Path(os.environ["ARCHIVE"])
NEW = Path(os.environ["NEW"])
LOG = ARC / "logs"
PY = sys.executable


def status(stage, **extra):
    record = dict(stage=stage, time_utc=datetime.now(timezone.utc).isoformat(), **extra)
    print(json.dumps(record), flush=True)
    tmp = ARC / "status.tmp"
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(ARC / "status.json")
    with (ARC / "events.jsonl").open("a") as f:
        print(json.dumps(record), file=f)


def execute(label, command, **extra):
    with (LOG / f"{label}.log").open("a") as log:
        print(datetime.now(timezone.utc), command, file=log, flush=True)
        subprocess.run(
            command,
            check=True,
            env=dict(os.environ, **extra),
            stdout=log,
            stderr=subprocess.STDOUT,
        )


def finish_external(label):
    pidfile = LOG / f"{label}.pid"
    if not pidfile.is_file():
        return
    done = LOG / f"{label}.exit"
    while not done.exists():
        if not Path(f"/proc/{int(pidfile.read_text())}").exists():
            time.sleep(2)
            if not done.exists():
                raise RuntimeError(f"Starter for {label} exited unexpectedly")
        time.sleep(10)
    if done.read_text().strip() != "0":
        raise RuntimeError(f"Check {label} logs")


def copy_file(src, dst):
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".partial")
    shutil.copyfile(src, tmp)
    assert tmp.stat().st_size == src.stat().st_size
    tmp.replace(dst)


def copy_tree(src, dst):
    for p in sorted(src.rglob("*")):
        if p.is_file():
            copy_file(p, dst / p.relative_to(src))


def archive_weights(name, model):
    copy_tree(model, ARC / "models" / name)
    if name.startswith("q"):
        # Preserve the four vote shards and their input order for each update.
        for p in (FAST / "temp_results").glob("*"):
            if p.suffix in (".log", ".json"):
                copy_file(p, ARC / "train_records" / p.name)


def train(role, name, initial, dataset, judge, bg):
    n = 5 if role == "questioner" else 15
    status(
        "train_" + name,
        initial=str(initial),
        data=str(dataset),
        judge=str(judge),
        steps=n,
    )
    model = FAST / "models" / name / f"global_step_{n}" / "actor/huggingface"
    if name == "q1":
        finish_external("q1")
    if not (LOG / f"{name}.weights.json").exists():
        if shutil.disk_usage(FAST).free < 53 * 1024**3:
            raise RuntimeError("Insufficient local checkpoint space")
        execute(
            name,
            ["bash", str(NEW / "train.sh"), role, name, str(initial), str(dataset)],
            RZERO_SOLVER=str(judge),
        )
    counts = json.loads((LOG / f"{name}.weights.json").read_text())
    assert counts["parameters_changed"] > 0 and list(model.glob("*.safetensors"))
    status("trained_" + name, **counts)
    bg.append(pool.submit(archive_weights, name, model))
    return model


def evaluate(name, model):
    status("evaluate_" + name)
    if name == "base":
        finish_external(name)
    path = FAST / "evaluation" / name
    if not (path / "summary.json").exists():
        execute(name, [PY, str(NEW / "infer.py"), name, "eval", str(model)])
        execute(name, [PY, str(NEW / "grade.py"), name])
    copy_tree(path, ARC / "evaluation" / name)
    summary = json.loads((path / "summary.json").read_text())
    status("evaluated_" + name, **summary["paper_decoding"]["macro"])


def make_pool(round_no, challenger, solver):
    name = f"pool{round_no}"
    root = FAST / "generated_question"
    path = root / f"{name}.parquet"
    if not (root / f"{name}.selection.json").exists():
        for kind, model in [("candidate", challenger), ("vote", solver)]:
            status(kind + "_" + name, model=str(model))
            execute(name, [PY, str(NEW / "infer.py"), name, kind, str(model)])
        execute(name, [PY, str(NEW / "assemble_pool.py"), name])
    report = json.loads((root / f"{name}.selection.json").read_text())
    for f in root.glob(name + "*"):
        copy_file(f, ARC / "generated_question" / f.name)
    status("assembled_" + name, **report)
    return path


def main():
    q = s = BASE
    bg = []
    for g in range(1, 4):
        q = train("questioner", f"q{g}", q, FAST / "prompts.parquet", s, bg)
        if g == 1:
            evaluate("base", BASE)
        dataset = make_pool(g, q, s)
        s = train("solver", f"s{g}", s, dataset, s, bg)
        evaluate(f"s{g}", s)
        for future in bg:
            future.result()
        bg = []
        status("finished_round", round_no=g)
    status("complete", rounds=3)


if __name__ == "__main__":
    with (ARC / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=2) as pool:
            try:
                main()
            except Exception as exc:
                status("failed", error=str(exc), detail=traceback.format_exc())
                raise
