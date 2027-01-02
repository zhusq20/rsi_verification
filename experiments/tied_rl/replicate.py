"""Queue paired replications after the original endpoint and archive have passed."""

import csv
import fcntl
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from design import OUT, STEPS, WORK, digest, read, save
from metrics import output

HERE = Path(__file__).resolve().parent
ROOT = OUT.parent
ORIGINAL = ROOT / "tied-01"
QUEUE = ROOT / "tied-replications-01"
SEEDS = (142, 242)
ARMS = "ACEF"


def folder(seed):
    return ORIGINAL if seed == 42 else ROOT / f"tied-01-s{seed}"


def environment(seed):
    path = str(folder(seed))
    return dict(
        os.environ,
        OUT=path,
        PAIRS=path,
        SOURCE_SPLIT=path,
        RSI_TRAIN_SEED=str(seed),
        CUDA_VISIBLE_DEVICES="",
    )


def plan(seed):
    base = ROOT / "partial-02" / "plan.json"
    original = ORIGINAL / "plan.json"
    ref = read(original)
    assert ref["seed"] == 42 and ref["source_plan"] == digest(base)
    rules = {**read(base)["arms"], **ref["arms"]}
    return dict(
        ref,
        seed=seed,
        arms={a: rules[a] for a in ARMS},
        replicates=digest(original),
        transient_cache=True,
        references="Frozen base samples only. Each arm starts from released weights.",
        order="Shuffle each epoch using seed + epoch (0..11).",
        sampling="seed * 1000000 + 128 * step + index (0..47). Fixed original eval seeds.",
        cache="Optimizer for local restart until training completes. Retain all five packed checkpoints.",
    )


def prepare():
    from prepare import check_rules

    assert (WORK / "verified").exists()
    check_rules()
    QUEUE.mkdir(exist_ok=True)
    manifest = {}
    for seed in SEEDS:
        dest = folder(seed)
        p = plan(seed)
        if not (dest / "plan.json").exists():
            dest.mkdir(exist_ok=False)
            for key, sha in {**p["sha"], "eligibility": p["eligibility"]}.items():
                name = key + ".json"
                shutil.copyfile(ORIGINAL / name, dest / name)
                assert digest(dest / name) == sha
            (dest / "base").symlink_to(
                (ORIGINAL / "base").resolve(), target_is_directory=True
            )
            for a in ARMS:
                (dest / a).mkdir()
            save(dest / "plan.json", p)
        assert read(dest / "plan.json") == p
        subprocess.run(
            [sys.executable, str(HERE / "preflight.py")],
            env=environment(seed),
            check=True,
        )
        manifest[str(seed)] = digest(dest / "plan.json")
    config = dict(
        original_seed=42,
        new_seeds=list(SEEDS),
        arms=ARMS,
        plans=manifest,
        primary="E-F, full rate on 80 eligible train problems at step 383. Show each seed.",
        summary="Report per-seed contrasts, mean of new seeds, mean and sample SD of all three. No pooling answers across runs.",
    )
    path = QUEUE / "plan.json"
    if path.exists():
        assert read(path) == config
    else:
        save(path, config)


def checked(seed):
    dest = folder(seed)
    marker = dest / "complete.json"
    if not marker.exists():
        return False
    info = read(marker)
    assert info["checked"] and info["steps"] == STEPS
    assert info["arms"] == ("EF" if seed == 42 else ARMS)
    assert info["report"] == digest(dest / "RESULTS_zh.md")
    for name, sha in read(dest / "results.json").items():
        assert digest(dest / name) == sha
    return True


def aggregate():
    runs = {}
    for seed in (42, *SEEDS):
        assert checked(seed)
        with (folder(seed) / "contrasts.csv").open() as f:
            runs[seed] = {
                (r["split"], r["band"], r["metric"], r["contrast"]): float(
                    r["estimate"]
                )
                for r in csv.DictReader(f)
            }
        assert runs[seed].keys() == runs[42].keys()
    rows = []
    for key in runs[42]:
        vals = [v[key] for v in runs.values()]
        rows.append(
            dict(
                zip(("split", "band", "metric", "contrast"), key),
                seed42=vals[0],
                seed142=vals[1],
                seed242=vals[2],
                new_mean=statistics.mean(vals[1:]),
                mean=statistics.mean(vals),
                seed_sd=statistics.stdev(vals),
            )
        )
    output(QUEUE / "contrasts.csv", rows)
    lines = [
        "# A、C、E、F 配对复现",
        "",
        "表中为第 383 步单次八测全过率差，单位为百分点。主比较是 80 道训练题的 E−F。两次复现均从发布权重开始。最后一列为三个训练种子的样本标准差，只有三个种子，估计仍不稳定。",
        "",
    ]
    for split, band, title in [
        ("train", "eligible", "80 道主分析训练题"),
        ("train", "all", "全部 383 道训练题"),
        ("test", "eligible", "20 道主分析留出题"),
        ("test", "all", "全部 93 道留出题"),
    ]:
        lines += [
            "## " + title,
            "",
            "|对比|42|142|242|新增两次均值|三次均值|标准差|",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            if (r["split"], r["band"], r["metric"]) == (split, band, "full"):
                keys = ["seed42", "seed142", "seed242", "new_mean", "mean", "seed_sd"]
                lines.append(
                    "|"
                    + r["contrast"]
                    + "|"
                    + "|".join(f"{r[k] * 100:.2f}" for k in keys)
                    + "|"
                )
        lines.append("")
    lines.append("[完整差值](contrasts.csv) · [复现计划](plan.json)")
    (QUEUE / "RESULTS_zh.md").write_text("\n".join(lines) + "\n")
    save(
        QUEUE / "complete.json",
        dict(checked=True, seeds=list(runs), report=digest(QUEUE / "RESULTS_zh.md")),
    )


def status(stage, seed=None):
    progress = {}
    for s in (42, *SEEDS):
        path = folder(s) / "status.json"
        progress[str(s)] = read(path) if path.exists() else {"state": "queued"}
    save(
        QUEUE / "status.json",
        dict(time=time.ctime(), pid=os.getpid(), stage=stage, seed=seed, runs=progress),
    )


def run():
    lock = (QUEUE / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = read(QUEUE / "plan.json")
    assert config["new_seeds"] == list(SEEDS)
    while not checked(42):
        status("waiting_for_original", 42)
        if read(ORIGINAL / "status.json")["blocked"]:
            raise RuntimeError("Original evaluation blocked")
        time.sleep(10)
    for seed in SEEDS:
        dest = folder(seed)
        assert digest(dest / "plan.json") == config["plans"][str(seed)]
        assert read(dest / "plan.json") == plan(seed)
        if checked(seed):
            continue
        print(time.ctime(), "launching", seed, flush=True)
        with (dest / "launch.log").open("a") as log:
            worker = subprocess.Popen(
                [sys.executable, "-u", str(HERE / "launch.py")],
                env=environment(seed),
                stdout=log,
                stderr=subprocess.STDOUT,
                pass_fds=(lock.fileno(),),
            )
            while worker.poll() is None:
                status("replicating", seed)
                time.sleep(15)
            if worker.returncode or not checked(seed):
                raise RuntimeError(f"Inspect {dest}/launch.log and status.json")
    aggregate()
    status("complete")


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:] == ["run"]:
        try:
            run()
        except BlockingIOError:
            raise
        except Exception:
            status("failed")
            raise
    else:
        sys.exit("Expected prepare or run")
