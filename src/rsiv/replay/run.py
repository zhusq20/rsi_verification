"""Replay every delivered verifier over all frozen candidates of its task; resumable.

    python -m rsiv.replay.run --run-dir DIR

A verifier's DecisionRows are appended together, and only once its whole replay has succeeded.
A ReplayInfraError appends a replay_errors row instead, and the next run retries the verifier.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import sys
import tempfile
import threading
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import yaml

from rsiv import paths
from rsiv.data.vb_dataset import DatasetIntegrityError, Task, load_tasks, verify_dataset
from rsiv.replay.bridge import Decision, ReplayInfraError, default_deny_roots, replay
from rsiv.replay.bundle import write_bundle
from rsiv.replay.sentinels import SOURCES
from rsiv.store import RunStore

CFG_PATH = paths.REPO / "configs/exp_a.yaml"
LOCK_NAME = ".replay.lock"
# The known-good checker of the host checks (the preflight and sentinel_ok). Its own copy of the
# always_pass source, taken at import: E0 grades the sentinels in SOURCES, and a broken sentinel
# under test must show up as E0's always_pass check, not as a broken host.
HOST_CHECK_SOURCE = SOURCES["always_pass"]


def _unreplayed(store: RunStore) -> dict[str, dict]:
    """The VerifierRows of delivered verifiers that have no DecisionRows, by verifier_id."""
    done = {r["verifier_id"] for r in store.rows("decisions")}
    return {v["verifier_id"]: v for v in store.rows("verifiers") if v["delivered"] and v["verifier_id"] not in done}


def _task(task_id: str) -> Task:
    return {t.task_id: t for t in load_tasks(paths.DATA_DIR / "hf")}[task_id]


def _host_check(store: RunStore, task_id: str, views: Path, deny_roots: list[Path], where: Path,
                prefix: str = "") -> list[Decision]:
    """Replay HOST_CHECK_SOURCE on `task_id` in a new dir `where`/<prefix><UTC ts>-<rand>/.

    Nothing goes to the decisions table. Raises ReplayInfraError as bridge.replay does.
    """
    where.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")
    check = Path(tempfile.mkdtemp(dir=where, prefix=prefix + stamp))
    bundle = write_bundle(check / "bundle", HOST_CHECK_SOURCE, _task(task_id), {"model": "sentinel-always_pass"})
    return replay(bundle, task_id, views, check / "always_pass.jsonl", deny_roots)


def _passed(d: Decision) -> bool:
    return d.execution_status == "completed" and d.verdict == "PASS"


def _sentinel_check(store: RunStore, task_id: str, views: Path, deny_roots: list[Path]) -> bool:
    """True iff the known-good checker completes with PASS on every candidate of `task_id`.

    Its bundle and output go under run_dir/sentinel_checks/<task_id>/.
    """
    try:
        decisions = _host_check(store, task_id, views, deny_roots, store.run_dir / "sentinel_checks" / task_id)
    except ReplayInfraError:
        return False
    return bool(decisions) and all(map(_passed, decisions))


def _preflight(store: RunStore, task_id: str, views: Path, deny_roots: list[Path]) -> None:
    """ReplayInfraError unless the known-good checker gets PASS on every candidate of `task_id`.

    The runner classifies a host fault as infrastructure only when the sandbox's stderr starts with
    "bwrap:"; any other host fault would be recorded as the verifiers' own errors. Bundle and output
    go under run_dir/sentinel_checks/preflight-<UTC ts>-<rand>/.
    """
    try:
        decisions = _host_check(store, task_id, views, deny_roots, store.run_dir / "sentinel_checks",
                                "preflight-")
    except ReplayInfraError as e:
        raise ReplayInfraError(f"replay preflight on {task_id}: {e}") from e
    failed = [d for d in decisions if not _passed(d)]
    if failed or not decisions:
        msg = (f"replay preflight on {task_id}: the always_pass sentinel gave "
               f"{len(decisions) - len(failed)}/{len(decisions)} PASS")
        if failed:
            msg += f"; first other: {failed[0].execution_status} {failed[0].verdict} {failed[0].error}"
        raise ReplayInfraError(msg)


def replay_all(run_dir: Path, views: Path = paths.DATA_DIR / "views", workers: int = 8) -> int:
    """Replay each delivered verifier in `run_dir` that has no decisions yet; return how many succeeded.

    First a preflight replays the known-good always_pass checker on the first such verifier's task
    and raises ReplayInfraError, before any verifier is replayed, unless every verdict is PASS.
    Then verifiers run in parallel on `workers` threads, each from store.final_bundle (its
    bundle_path, else the store's bundle dir of a moved run dir). A success appends all the verifier's
    DecisionRows in one batch. A ReplayInfraError appends {verifier_id, task_id, error, attempt,
    sentinel_ok} to replay_errors instead; the next call retries the verifier at a fresh
    store.replay_out path. sentinel_ok is True when the always_pass sentinel replays fine on the
    same task (checked once per task per call): the host is sound, so the checker itself caused the
    infrastructure classification (e.g. its stderr began with "bwrap:", or its bundle is missing or
    corrupt). Any other exception stops the call; verifiers already replayed keep their rows.
    """
    store = RunStore(run_dir)
    pending = _unreplayed(store)
    if not pending:
        return 0
    attempts = Counter(e["verifier_id"] for e in store.rows("replay_errors"))
    deny = default_deny_roots()
    _preflight(store, next(iter(pending.values()))["task_id"], views, deny)
    sentinel: dict[str, bool] = {}
    task_locks: dict[str, threading.Lock] = {}

    def sentinel_ok(task_id: str) -> bool:
        with task_locks.setdefault(task_id, threading.Lock()):  # dict.setdefault is atomic
            if task_id not in sentinel:
                sentinel[task_id] = _sentinel_check(store, task_id, views, deny)
            return sentinel[task_id]

    def work(v: dict) -> tuple[bool, str]:
        vid, task_id = v["verifier_id"], v["task_id"]
        try:
            decisions = replay(store.final_bundle(v), task_id, views, store.replay_out(vid), deny)
        except ReplayInfraError as e:
            row = {"verifier_id": vid, "task_id": task_id, "error": str(e), "attempt": attempts[vid] + 1,
                   "sentinel_ok": sentinel_ok(task_id)}
            store.append("replay_errors", row)
            return False, f"replay error, attempt {row['attempt']}, sentinel_ok={row['sentinel_ok']}: {str(e)[:300]}"
        store.append_many("decisions", [{
            "verifier_id": vid, "task_id": task_id, "candidate_id": d.candidate_id, "verdict": d.verdict,
            "execution_status": d.execution_status, "error": d.error,
            "payload_blob": None if d.payload is None else store.put_text(
                json.dumps(d.payload, ensure_ascii=False, sort_keys=True)),
            "wall_ms": d.wall_ms,
        } for d in decisions])
        return True, f"{len(decisions)} decisions"

    replayed = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(work, v): vid for vid, v in pending.items()}
        try:
            for n, f in enumerate(as_completed(futures), 1):
                ok, status = f.result()
                replayed += ok
                print(f"[{n}/{len(futures)}] {futures[f]}: {status}", file=sys.stderr, flush=True)
        except BaseException:
            ex.shutdown(wait=False, cancel_futures=True)
            raise
    return replayed


def check_run_dir(run_dir: Path) -> Path:
    """`run_dir` resolved. ValueError unless it lies inside paths.RUNS_DIR, a deny root of every sandbox."""
    resolved, runs = Path(run_dir).resolve(), paths.RUNS_DIR.resolve()
    if resolved == runs or not resolved.is_relative_to(runs):
        raise ValueError(f"--run-dir must lie inside {runs}, which every sandbox denies; got {resolved}")
    return resolved


@contextmanager
def replay_lock(run_dir: Path) -> Iterator[bool]:
    """Try to hold run_dir/.replay.lock exclusively for the block; yield whether it is held.

    RunStore repairs torn table tails assuming one writer process per run dir.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / LOCK_NAME, "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def replay_workers() -> int:
    """configs/exp_a.yaml: replay_workers."""
    return yaml.safe_load(CFG_PATH.read_text())["replay_workers"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rsiv.replay.run", description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True, type=Path)
    args = ap.parse_args(argv)
    try:
        run_dir = check_run_dir(args.run_dir)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    if not run_dir.is_dir():
        print(f"no run dir at {run_dir}", file=sys.stderr)
        return 2
    with replay_lock(run_dir) as held:
        if not held:
            print(f"another replay process holds {run_dir / LOCK_NAME}; not starting", file=sys.stderr)
            return 4
        try:
            verify_dataset(paths.DATA_DIR / "hf")
        except (DatasetIntegrityError, OSError, ValueError) as e:
            print(f"dataset check failed: {e}; no verifier was replayed", file=sys.stderr)
            return 2
        try:
            n = replay_all(run_dir, workers=replay_workers())
        except ReplayInfraError as e:  # only the preflight raises it: per-verifier errors are recorded
            print(f"{e}; no verifier was replayed", file=sys.stderr)
            return 5
        left = _unreplayed(RunStore(run_dir))
    print(f"replayed {n} verifiers")
    if left:
        print(f"{len(left)} delivered verifiers have no decisions (see replay_errors); rerun to retry")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
