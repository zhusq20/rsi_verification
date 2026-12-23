"""Follow frozen Eurus checkpoints on judge-only devices. Never write into seed-42."""

import argparse
import fcntl
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from fixed_design import ARMS, EVAL, EVAL_LIMIT, MODEL, design, read, save, write
from fixed_summary import saved_step, summarize

RUN = Path("runs/tango/fixed-judge-eurus-02/seed-42")
STUDY = RUN.parent
OUT = STUDY / "math500-4096"
LOG = OUT / "logs"
REPORT = Path("research_notes/fixed_judge_eurus_02/math500_4096")
GPU_IDS = (0, 1, 2)


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def cases(t):
    return [f"{arm}-{t}" for arm in (ARMS if t else ["baseline"])]


def schedule():
    return {
        "source": RUN.name,
        "design_sha256": checksum(RUN / "design.json"),
        "questions_sha256": checksum(RUN / "eval.jsonl"),
        "seed": 42,
        "eval_steps": list(EVAL),
        "arms": list(ARMS),
        "max_tokens": EVAL_LIMIT,
        "context": 6144,
        "temperature": 0,
        "per_checkpoint": 500,
        "step_zero_shared": True,
        "training_max_tokens": 2048,
        "archived_max_tokens": 1536,
        "primary_step": EVAL[-1],
    }


def available(run, step):
    """Wait for the ordinary writer to publish all files before reading a step."""
    return all(
        (run / arm / f"eval-{step}.jsonl").is_file()
        and (not step or (run / arm / f"ckpt-{step}" / "update.json").is_file())
        for arm in (ARMS if step else ["baseline"])
    )


def published(out, case):
    arm, step = case.split("-")
    return out / "verified" / arm / f"eval-{step}.jsonl"


@lru_cache
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL, local_files_only=True)


def verify(case, cfg, test, recheck=False):
    from length_analysis import audit, cap_sweep, totals

    target = published(OUT, case)
    folder = OUT / case
    record = folder / "checked.json"
    if not recheck and target.is_file() and record.is_file():
        return
    print("AUDIT", case, time.time(), flush=True)
    rows = audit(case, tokenizer(), test, cfg, directory=OUT)
    stamp = json.loads((folder / "metadata.json").read_text())
    summary = dict(
        adapter=stamp["adapter"],
        max_tokens=stamp["max_tokens"],
        hashes={
            name: checksum(folder / name)
            for name in ("results.jsonl", "outputs.jsonl", "metadata.json")
        },
        totals=totals(case, rows),
        limits=list(cap_sweep(case, rows)),
    )
    if record.is_file() and json.loads(record.read_text()) != summary:
        raise ValueError(f"Audit mismatch in {record}")
    save(record, summary)
    # One immutable file, available to summary readers only after all checks pass.
    target.parent.mkdir(exist_ok=True, parents=True)
    source = folder / "results.jsonl"
    if not target.is_file():
        target.symlink_to(os.path.relpath(source, target.parent))
    if target.resolve() != source.resolve():
        raise RuntimeError(f"Incorrect publication link for {case}")
    print("VERIFIED", case, summary["totals"]["new_4096"], time.time(), flush=True)


def idle_device(gpu):
    with (LOG / f"gpu-{gpu}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True


def dispatch(todo):
    # During backfill the three workers already share a common queue.
    if not todo or not all(idle_device(g) for g in GPU_IDS):
        return []
    placement = json.loads((OUT / "inline.json").read_text())
    if list(GPU_IDS) != placement["backfill_devices"]:
        raise RuntimeError("Backfill GPU assignment changed")
    if any(int(c.split("-")[1]) >= placement["first_step"] for c in todo):
        raise ValueError("New evaluation steps are handled by the live solvers")
    devices = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=20,
    )
    free = {
        int(i): int(n) for i, n in (line.split(",") for line in devices.splitlines())
    }
    workers = []
    for g in GPU_IDS:
        if len(workers) == len(todo):
            break
        if free.get(g, 0) < 33 * 1024:
            continue
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=str(g),
            VLLM_USE_V1="0",
            VLLM_NO_USAGE_STATS="1",
            VLLM_DISABLE_COMPILE_CACHE="1",
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
            VLLM_PORT=str(39700 + 100 * g),
            MASTER_PORT=str(37800 + g),
        )
        cmd = [
            "flock",
            "-n",
            "-F",
            str(LOG / f"gpu-{g}.lock"),
            sys.executable,
            "-u",
            str(Path(__file__).with_name("length_recheck.py")),
            str(OUT),
            *todo,
        ]
        with (LOG / f"{g}.log").open("a") as log:
            p = subprocess.Popen(
                cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=env
            )
        write(LOG / f"{g}.pid", str(p.pid) + "\n")
        workers.append(p)
        print("LAUNCH", g, p.pid, todo, time.time(), flush=True)
    return workers


def update(cfg, test, ready, *, recheck=False):
    all_cases = [case for t in ready for case in cases(t)]
    audited = []
    for case in all_cases:
        if (OUT / case / "results.jsonl").is_file():
            verify(case, cfg, test, recheck)
            audited.append(case)
    paired = [t for t in ready if set(cases(t)).issubset(audited)]
    status = dict(
        max_tokens=EVAL_LIMIT,
        training_step=min(saved_step(RUN / a) for a in ARMS),
        available_steps=ready,
        verified_steps=paired,
        verified_models=len(audited),
        required_so_far=len(all_cases),
        verified_generations=len(audited) * len(test),
        pending=[item for item in all_cases if item not in audited],
        total_models=sum(len(cases(t)) for t in EVAL),
        complete=paired == list(EVAL),
    )
    save(OUT / "status.json", status)
    return status


def refresh(status):
    with (STUDY / "summary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        summarize(STUDY, archived=True)
        summarize(STUDY)
    if status["verified_steps"] and (REPORT / "plot.py").is_file():
        subprocess.run([sys.executable, str(REPORT / "plot.py")], check=True)


def main(args):
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled for verification")
    cfg = design(RUN)
    assert cfg["eval_steps"] == list(EVAL) and cfg["seed"] == 42
    assert cfg["eval_limit"] == 1536 and cfg["limit"] == 2048 and EVAL_LIMIT == 4096
    assert cfg["dataset"]["repo"] == "PRIME-RL/Eurus-2-RL-Data"
    test = read(RUN / "eval.jsonl")
    assert len(test) == len({q["id"] for q in test}) == 500
    plan = schedule()
    manifest = OUT / "plan.json"
    if manifest.exists() and json.loads(manifest.read_text()) != plan:
        raise RuntimeError("Evaluation plan or inputs changed")
    if args.watch:
        save(manifest, plan)
    workers = []
    prior = None
    prev_train = None
    last_attempt = 0
    while True:
        try:
            ready = [t for t in EVAL if available(RUN, t)]
            todo = [
                c
                for t in ready
                for c in cases(t)
                if not (OUT / c / "results.jsonl").exists()
            ]
            workers = [p for p in workers if p.poll() is None]
            if (
                args.watch
                and todo
                and not workers
                and time.monotonic() - last_attempt > 60
                and (STUDY / "state").read_text().strip() in ("running", "exit 0")
            ):
                workers = dispatch(todo)
                if workers:
                    last_attempt = time.monotonic()
            status = update(cfg, test, ready, recheck=args.recheck)
            if args.watch:
                if prior != status["verified_steps"]:
                    refresh(status)
                    prior = status["verified_steps"]
                elif prev_train != status["training_step"]:
                    with (STUDY / "summary.lock").open("a") as lock:
                        fcntl.flock(lock, fcntl.LOCK_EX)
                        summarize(STUDY, archived=True)
                        summarize(STUDY)
            if prev_train != status["training_step"] or not args.watch:
                print("STATUS", status, time.time(), flush=True)
            prev_train = status["training_step"]
            if not args.watch or status["complete"]:
                return
        except Exception:
            if not args.watch:
                raise
            traceback.print_exc()
            time.sleep(40)
        time.sleep(15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--watch",
        action="store_true",
        help="Publish verified results and follow the scheduled checkpoints through step 500",
    )
    mode.add_argument(
        "--recheck",
        action="store_true",
        help="Check all available records again on CPU",
    )
    LOG.mkdir(parents=True, exist_ok=True)
    with (LOG / "study.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(parser.parse_args())
