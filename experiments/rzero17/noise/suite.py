"""Run the 3 x 3 paired comparison sequentially, round by round."""

from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

from reward_noise import ARMS, SEED, audit_round

ROOT = Path(os.environ["RUN"])
SHARED = ROOT / "shared"
SCRATCH = Path(os.environ["SCRATCH"])
ACTIVE = SCRATCH / "current"
UPSTREAM = Path(os.environ["TMPWORK"]) / "upstream"
NEW = Path(os.environ["NEW"])
HERE = NEW / "noise"


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def results():
    table = {}
    for arm in ARMS:
        table[arm] = [
            json.loads(f.read_text())
            for f in sorted((ROOT / arm).glob("round[123].json"))
        ]
    return table


def status(stage, **fields):
    row = dict(stage=stage, time_utc=datetime.now(timezone.utc).isoformat(), **fields)
    print(json.dumps(row), flush=True)
    with (ROOT / "events.jsonl").open("a") as out:
        print(json.dumps(row), file=out)
    write(ROOT / "status.json", dict(**row, completed=results()))


def setup(arm):
    arc = ROOT / arm
    fast = SCRATCH / arm
    if (arc / "provenance/arm.json").exists():
        assert fast.is_dir()
        return
    for folder in (
        "models",
        "generated_question",
        "evaluation",
        "logs",
        "temp_results",
    ):
        (fast / folder).mkdir(parents=True, exist_ok=True)
    for folder in (
        "models",
        "generated_question",
        "evaluation",
        "logs",
        "train_records",
        "noise",
    ):
        (arc / folder).mkdir(parents=True, exist_ok=True)
    for name in (
        "Qwen3-1.7B-Base",
        "prompts.parquet",
        "models/q1",
        "generated_question/pool1.parquet",
    ):
        src = SCRATCH / "shared" / name
        assert src.exists()
        if not (fast / name).exists():
            (fast / name).symlink_to(src)
    # Keep the common logs, original votes, and model provenance with each arm.
    for folder in ("logs", "generated_question", "train_records", "provenance"):
        shutil.copytree(SHARED / folder, arc / folder, dirs_exist_ok=True)
    for name in ("models/q1", "evaluation/base"):
        target = arc / name
        if not target.exists():
            target.symlink_to(os.path.relpath(SHARED / name, target.parent))
    shutil.copyfile(SHARED / "events.jsonl", arc / "events.jsonl")
    write(
        arc / "provenance/arm.json",
        dict(
            arm=arm,
            seed=SEED,
            common="../shared",
            fpr=0.1 if arm == "FP-10" else 0,
            fnr=0.1 if arm == "FN-10" else 0,
            solver_steps_per_round=15,
            rounds=3,
        ),
    )


def release_shards(branch, key):
    # Only disposable local FSDP shards from finished roles in this experiment.
    directory = SCRATCH / branch / "models" / key
    assert directory.resolve() == directory
    merged = list((ROOT / branch / "models" / key).glob("*.safetensors"))
    assert merged and all(path.stat().st_size > 0 for path in merged)
    for part in directory.glob("global_step_*/actor/*_world_size_*_rank_*.pt"):
        part.unlink()


def prepare():
    assert json.loads((SHARED / "status.json").read_text())["stage"] == "shared_ready"
    assert ACTIVE.is_symlink() and ACTIVE.parent == SCRATCH
    patch = HERE / "trainer.patch"
    if (
        "from reward_noise import apply"
        not in (UPSTREAM / "verl/trainer/ray_trainer.py").read_text()
    ):
        subprocess.run(["git", "apply", str(patch)], cwd=UPSTREAM, check=True)
    shutil.copyfile(HERE / "reward_noise.py", UPSTREAM / "reward_noise.py")
    release_shards("shared", "q1")
    for arm in ARMS:
        setup(arm)


def run_one(arm, generation):
    target = ROOT / arm
    if (target / f"round{generation}.json").exists():
        audit_round(target, generation)
        return
    # Never change the active directory until all workers and archival jobs have exited.
    link = SCRATCH / "next"
    link.symlink_to(SCRATCH / arm)
    link.replace(ACTIVE)
    status("running", arm=arm, generation=generation)
    env = dict(
        os.environ,
        ARCHIVE=str(target),
        RZERO_ARM=arm,
        HF_DATASETS_CACHE=str(SCRATCH / arm / "hf-datasets"),
    )
    subprocess.run(
        [sys.executable, str(HERE / "branch.py"), str(generation)], env=env, check=True
    )
    release_shards(arm, f"s{generation}")
    if generation > 1:
        release_shards(arm, f"q{generation}")
    status("finished_round", arm=arm, generation=generation)


def main():
    prepare()
    failed = {}
    for generation in range(1, 4):
        for arm in ARMS:
            if arm in failed:
                continue
            try:
                run_one(arm, generation)
            except Exception:
                failed[arm] = traceback.format_exc()
                status(
                    "branch_failed", arm=arm, generation=generation, error=failed[arm]
                )
    for arm in ARMS:
        if arm in failed:
            continue
        try:
            for script in ("summary.py", "audit.py", "format_check.py"):
                with (ROOT / arm / "logs" / (script[:-3] + ".log")).open("a") as log:
                    subprocess.run(
                        [sys.executable, str(NEW / script), str(ROOT / arm)],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
        except Exception:
            failed[arm] = traceback.format_exc()
    write(ROOT / "comparison.json", results())
    status("failed" if failed else "complete", errors=failed)
    return int(bool(failed))


if __name__ == "__main__":
    with (ROOT / "suite.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            sys.exit(main())
        except Exception:
            status("failed", error=traceback.format_exc())
            raise
