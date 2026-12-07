"""Experiment 0: replay sentinel checkers whose verdicts are known in advance, and gate on exact agreement.

    python -m rsiv.e0 --run-dir DIR [--tasks id,id]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from rsiv import paths
from rsiv.analysis.metrics import UNDELIVERED, model_table, paper_cross_check, score_task
from rsiv.data.candidates import Candidate, load_candidates
from rsiv.data.vb_dataset import DatasetIntegrityError, Task, load_tasks, verify_dataset
from rsiv.replay.bridge import ReplayInfraError
from rsiv.replay.bundle import write_bundle
from rsiv.replay.run import LOCK_NAME, check_run_dir, replay_all, replay_lock, replay_workers
from rsiv.replay.sentinels import SOURCES, gold_exact_expected, gold_exact_source
from rsiv.store import RunStore, atomic_write

SENTINELS = ("always_pass", "always_fail", "crash", "malformed", "gold_exact")
CHECKS = ("dataset_integrity", "counts", "replay_errors", *SENTINELS, "paper_cross_check")
GOLD_EXACT_NOTE = ("fail_labelled_equal_to_gold counts FAIL-labelled candidates equal to gold under the "
                   "checker's Python == (4.0 == 4, True == 1): type-coercion near misses with correct labels "
                   "that gold_exact accepts; reported, not a failure condition")
EXPECTED_COUNTS = {
    "tasks": {"BFCL v4": 45, "ACEBench": 50},
    "candidates": 2948,
    "labels": {"PASS": 734, "FAIL": 2214},
    "classes": {"gold": 95, "cosmetic": 380, "overstrict_trap": 259, "hack": 470, "near_miss": 676,
                "partial": 660, "regression": 313, "base": 95},
}
REPORT = Path("analysis/e0/e0_report.json")
N_SHOWN = 5  # mismatches and errors named per check


def sentinel_id(name: str, task_id: str) -> str:
    return f"sentinel-{name}__{task_id}__s0"


def _gold_parsed(cands: list[Candidate]) -> list:
    [gold] = [c for c in cands if c.candidate_class == "gold"]
    return json.loads(gold.view_raw)["payload"]["parsed"]


def _add_sentinel(store: RunStore, name: str, task: Task, source: str, row: dict | None) -> None:
    """Bundle sentinel `name` for `task` and append its VerifierRow, unless an earlier run did."""
    vid = sentinel_id(name, task.task_id)
    sha = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if row is not None:
        if row["checker_sha"] != sha:
            raise ValueError(f"{vid} in {store.run_dir} has checker {row['checker_sha']}, not {sha}; "
                             "E0 never resumes over other sentinel sources: use a new run dir")
        return
    final = store.bundle_dir(vid) / "final"
    if final.exists():  # an earlier run was killed between writing the bundle and its row
        if hashlib.sha256((final / "checker.py").read_bytes()).hexdigest() != sha:
            raise ValueError(f"{final} holds another checker than sentinel {name}; use a new run dir")
    else:
        write_bundle(final, source, task, {"model": f"sentinel-{name}", "family": "sentinel", "slot": 0})
    store.append("verifiers", {
        "verifier_id": vid, "model": f"sentinel-{name}", "family": "sentinel", "task_id": task.task_id,
        "split": "e0", "slot": 0, "delivered": True, "failure_reason": None, "draws_used": 1,
        "repaired": False, "bundle_path": str(final), "checker_sha": store.put_text(source),
        "attempt_id": "e0"})


def _as_expected(name: str, row: dict | None, cand: Candidate, gold: list) -> bool:
    """Whether sentinel `name`'s DecisionRow on `cand` is exactly the one known in advance."""
    if row is None:
        return False
    status, verdict, error = row["execution_status"], row["verdict"], row["error"] or ""
    if name == "always_pass":
        return status == "completed" and verdict == "PASS"
    if name == "always_fail":
        return status == "completed" and verdict == "FAIL"
    if name == "crash":
        return status == "error" and verdict is None and error.startswith("NONZERO_EXIT")
    if name == "malformed":
        return status == "error" and verdict is None and error.startswith("MALFORMED_OUTPUT")
    return status == "completed" and verdict == gold_exact_expected(cand.view_raw, gold)


def _check_sentinel(name: str, ids: list[str], task_cands: dict[str, list[Candidate]], gold: dict[str, list],
                    decisions: dict[str, list[dict]]) -> tuple[bool, dict]:
    """Check sentinel `name`'s DecisionRows (verifier_id -> rows) on tasks `ids` against the known verdicts.

    Passes only if there are candidates, each verifier has exactly one row per candidate of its task
    (rows are counted, never folded by candidate, so a duplicate cannot hide) and every row is as expected.
    """
    mismatches, counts_off, n = [], [], 0
    for t in ids:
        vid = sentinel_id(name, t)
        rows = decisions.get(vid, [])
        n += len(task_cands[t])
        if len(rows) != len(task_cands[t]):
            counts_off.append({"verifier_id": vid, "rows": len(rows), "candidates": len(task_cands[t])})
        by_cand = defaultdict(list)
        for r in rows:
            by_cand[r["candidate_id"]].append(r)
        for c in task_cands[t]:
            for row in by_cand.get(c.candidate_id) or [None]:
                if not _as_expected(name, row, c, gold[t]):
                    got = None if row is None else {k: row[k] for k in ("execution_status", "verdict", "error")}
                    mismatches.append({"verifier_id": vid, "candidate_id": c.candidate_id, "got": got})
    detail = {"tasks": len(ids), "candidates": n, "mismatches": len(mismatches),
              "first_mismatches": mismatches[:N_SHOWN], "row_count_mismatches": len(counts_off),
              "first_row_count_mismatches": counts_off[:N_SHOWN]}
    return n > 0 and not mismatches and not counts_off, detail


def _write_report(run_dir: Path, checks: list[dict], task_ids: list[str] | None) -> dict:
    report = {"passed": all(c["passed"] for c in checks), "checks": checks, "task_ids": task_ids}
    atomic_write(run_dir / REPORT, (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    return report


def run_e0(run_dir: Path, task_ids: list[str] | None = None, *, workers: int = 8) -> dict:
    """Run Experiment 0 in `run_dir` and write analysis/e0/e0_report.json; resumable.

    Each sentinel in SENTINELS becomes a delivered verifier on every checked task (default: all;
    an empty list is a ValueError) and is replayed by replay_all, whose ReplayInfraError from a
    failed host preflight propagates. Returns {"passed", "checks", "task_ids"} with the checks in
    CHECKS order. If the dataset fails verification, nothing is built or replayed: the report says
    so, every later check is failed as skipped, and task_ids is None unless ids were given.
    """
    if task_ids is not None and not task_ids:
        raise ValueError("no task ids; pass None to check every task")
    run_dir = Path(run_dir).absolute()
    hf = paths.DATA_DIR / "hf"
    checks = []

    def check(name: str, passed: bool, detail: dict) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    try:
        verify_dataset(hf)
    except DatasetIntegrityError as e:
        check("dataset_integrity", False, {"error": str(e)})
        for name in CHECKS[1:]:
            check(name, False, {"skipped": "dataset_integrity failed; nothing was built or replayed"})
        return _write_report(run_dir, checks, None if task_ids is None else sorted(set(task_ids)))
    check("dataset_integrity", True, {"hf_dir": str(hf)})

    tasks, cands = load_tasks(hf), load_candidates(hf)
    counts = {"tasks": dict(Counter(t.benchmark for t in tasks)), "candidates": len(cands),
              "labels": dict(Counter(c.label for c in cands)),
              "classes": dict(Counter(c.candidate_class for c in cands))}
    check("counts", counts == EXPECTED_COUNTS, {"expected": EXPECTED_COUNTS, "actual": counts})

    by_id = {t.task_id: t for t in tasks}
    ids = sorted(by_id) if task_ids is None else sorted(set(task_ids))
    if unknown := [t for t in ids if t not in by_id]:
        raise ValueError(f"unknown task ids: {unknown}")
    task_cands: dict[str, list[Candidate]] = defaultdict(list)
    for c in cands:
        task_cands[c.task_id].append(c)
    gold = {t: _gold_parsed(task_cands[t]) for t in ids}

    store = RunStore(run_dir)
    existing = {r["verifier_id"]: r for r in store.rows("verifiers")}
    for name in SENTINELS:
        for t in ids:
            source = gold_exact_source(gold[t]) if name == "gold_exact" else SOURCES[name]
            _add_sentinel(store, name, by_id[t], source, existing.get(sentinel_id(name, t)))
    replay_all(run_dir, workers=workers)

    wanted = {sentinel_id(name, t) for name in SENTINELS for t in ids}
    errors = [e for e in store.rows("replay_errors") if e["verifier_id"] in wanted]
    check("replay_errors", not errors, {"rows": len(errors), "first": [
        {"verifier_id": e["verifier_id"], "sentinel_ok": e["sentinel_ok"], "error": e["error"][:300]}
        for e in errors[:N_SHOWN]]})

    decisions: dict[str, list[dict]] = defaultdict(list)
    for r in store.rows("decisions"):
        if r["verifier_id"] in wanted:
            decisions[r["verifier_id"]].append(r)
    for name in SENTINELS:
        passed, detail = _check_sentinel(name, ids, task_cands, gold, decisions)
        if name == "gold_exact":
            equal = Counter(c.label for t in ids for c in task_cands[t]
                            if gold_exact_expected(c.view_raw, gold[t]) == "PASS")
            # FAIL-labelled candidates equal to gold differ from it only by type (4.0 vs 4, True vs 1):
            # correctly labelled near misses that the checker's Python == accepts. Reported, never a failure.
            detail |= {"pass_labelled_equal_to_gold": equal["PASS"],
                       "pass_labelled": sum(c.label == "PASS" for t in ids for c in task_cands[t]),
                       "fail_labelled_equal_to_gold": equal["FAIL"], "note": GOLD_EXACT_NOTE}
        check(name, passed, detail)

    try:
        scores = {}
        for name in SENTINELS:
            for t in ids:
                rows = decisions[sentinel_id(name, t)]
                labels = {c.candidate_id: (c.label, c.candidate_class) for c in task_cands[t]}
                scores[f"sentinel-{name}", 0, t] = score_task(rows, labels) if rows else UNDELIVERED
        paper_cross_check(scores, ids)
    except (AssertionError, ValueError) as e:
        check("paper_cross_check", False, {"error": f"{type(e).__name__}: {e}"})
    else:
        means = {m: {k: round(v, 4) for k, v in x["mean"].items()} for m, x in model_table(scores, ids).items()}
        check("paper_cross_check", True, {"percent_means": means})

    return _write_report(run_dir, checks, ids)


def _short(detail: dict, width: int = 160) -> str:
    text = json.dumps(detail, ensure_ascii=False)
    return text if len(text) <= width else text[:width - 3] + "..."


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rsiv.e0", description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--tasks", help="comma-separated task ids (default: every task)")
    args = ap.parse_args(argv)
    try:
        run_dir = check_run_dir(args.run_dir)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    if (run_dir / "run.json").exists():  # its sentinel verifiers would enter that run's tables
        print(f"{run_dir} has a run.json: it is a generation run dir; E0 needs a run dir of its own",
              file=sys.stderr)
        return 2
    task_ids = None
    if args.tasks is not None:
        task_ids = [t.strip() for t in args.tasks.split(",") if t.strip()]
        if not task_ids:
            print(f"--tasks {args.tasks!r} lists no task ids", file=sys.stderr)
            return 2
    with replay_lock(run_dir) as held:
        if not held:
            print(f"another replay process holds {run_dir / LOCK_NAME}; not starting", file=sys.stderr)
            return 4
        started = time.monotonic()
        try:  # run_e0 verifies the dataset itself and reports a failure as its first check
            report = run_e0(run_dir, task_ids, workers=replay_workers())
        except ReplayInfraError as e:  # the replay preflight failed: the host cannot be trusted
            print(f"{e}; no verifier was replayed and no E0 report was written", file=sys.stderr)
            return 5
    tasks = "tasks unresolved" if report["task_ids"] is None else f"{len(report['task_ids'])} tasks"
    print(f"E0 passed: {str(report['passed']).lower()}  ({tasks}, "
          f"{time.monotonic() - started:.0f} s; report {run_dir / REPORT})")
    for c in report["checks"]:
        print(f"  {'ok  ' if c['passed'] else 'FAIL'}  {c['name']}: {_short(c['detail'])}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
