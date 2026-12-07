"""Replay a checker bundle over every frozen candidate of its task, through the vendored
VerifierBench runner (third_party/verifierbench/runtime/pipeline/runner.py) under bubblewrap.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from rsiv import paths
from rsiv.data.vb_dataset import Task
from rsiv.data.views import build_smoke_views

RUNNER = paths.VENDOR_RUNTIME / "pipeline" / "runner.py"
_INFRA_ERROR_TYPES = ("infrastructure", "stale_generation")
# Outer bound on one runner process. The runner itself kills each candidate run after 60 s
# (runner.py WALL_CLOCK) and, with --workers 1, runs a task's candidates one after another.
RUNNER_TIMEOUT_BASE_S = 120
RUNNER_TIMEOUT_PER_CANDIDATE_S = 60


class ReplayInfraError(RuntimeError):
    """The replay yielded no trustworthy decisions; none of its rows may be recorded."""


@dataclass(frozen=True)
class Decision:
    candidate_id: str
    verdict: str | None
    execution_status: str
    error: str | None
    payload: dict | None
    wall_ms: int


@dataclass(frozen=True)
class SmokeResult:
    ok: bool
    verdict: str | None
    error: str | None


def default_deny_roots() -> list[Path]:
    # Created first so the runs dir is denied even before any run has written to it.
    paths.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    return [p for p in (paths.DATA_DIR, paths.RUNS_DIR, Path.home() / ".apiopt") if p.exists()]


def _checker_interpreter() -> str:
    """The resolved path of this interpreter.

    The sandbox binds only realpath(sys.base_prefix) and realpath(sys.prefix), so the venv's
    bin/python, which links through uv's minor-version alias dir (cpython-3.12-<platform> ->
    cpython-3.12.<patch>-<platform>), does not resolve inside it. The resolved binary does:
    the same CPython, standard library only, which is what the generation contract promises.
    """
    return os.path.realpath(sys.executable)


def _stage_bundle(bundle: Path) -> Path:
    """Copy the bundle to a fresh temp dir and point its entrypoint at this interpreter."""
    staged = Path(tempfile.mkdtemp(prefix="rsiv-bundle-"))
    try:
        # symlinks=True: a symlink stays a symlink, which the runner's validate_bundle rejects.
        shutil.copytree(bundle, staged, symlinks=True, dirs_exist_ok=True)
        mf = staged / "manifest.json"
        manifest = json.loads(mf.read_text())
        manifest["entrypoint"]["argv"][0] = _checker_interpreter()
        mf.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise
    return staged


def _child_env(deny_roots: list[Path], src_root: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("VGB_", "V4V_"))}
    env["VGB_DENY_ROOTS"] = ":".join(str(p) for p in deny_roots)
    # The runner always imports capabilities/registry.py, which refuses to load without a
    # benchmark source root (vendored scripts/replay.py sets it too). AST tasks never use
    # one, so it is an empty directory.
    env["VGB_SRC_ROOT"] = str(src_root)
    return env


def _tail(path: Path, n: int = 800) -> str:
    return path.read_bytes()[-n:].decode(errors="replace").strip()


def _read_rows(out: Path) -> list[dict] | None:
    """The runner's rows, or None if it left no readable output.

    Lines end at "\n" only: the runner writes U+2028, U+2029 and U+0085 raw inside JSON strings (a
    checker's stderr tail), and str.splitlines would split a row on them.
    """
    try:
        lines = out.read_text(encoding="utf-8").split("\n")
        if lines[-1] == "":
            lines.pop()
        return [json.loads(line) for line in lines]
    except (OSError, ValueError):
        return None


def _audited_payload(audit_root: Path, row: dict) -> dict | None:
    audit = row["decision_audit"]
    raw = (audit_root / audit["file"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != audit["sha256"]:
        raise ReplayInfraError(f"decision audit sha256 mismatch for {row['candidate_handle']}")
    rec = json.loads(raw)
    if (rec["task"], rec["candidate"]) != (row["task_handle"], row["candidate_handle"]):
        raise ReplayInfraError(f"decision audit identity mismatch for {row['candidate_handle']}")
    return rec["verifier_payload_untrusted"]


def replay(bundle: Path, task_id: str, views: Path, out: Path, deny_roots: list[Path]) -> list[Decision]:
    """Run `bundle` on every candidate in views/public/<task_id>/candidates/.

    Writes the runner's rows to `out`, its audit dir to `<out>.decisions` and its console
    output to `out.with_suffix(".log")`; refuses to start if any of them exists. Each verdict is
    the audited payload's. Raises ReplayInfraError when no decision can be trusted, including when
    the runner outlives RUNNER_TIMEOUT_BASE_S + RUNNER_TIMEOUT_PER_CANDIDATE_S per candidate.
    """
    if not deny_roots:
        raise ValueError("deny_roots is empty; the runner would fall back to its built-in defaults")
    if any(":" in str(p) for p in deny_roots):
        raise ValueError("a deny root contains ':', the VGB_DENY_ROOTS separator")
    out, views = Path(out).absolute(), Path(views).absolute()
    audit_root, log = Path(f"{out}.decisions"), out.with_suffix(".log")
    if log == out:
        raise ValueError(f"out must not end in .log: {out}")
    for p in (out, audit_root, log):
        if os.path.lexists(p):
            raise ReplayInfraError(f"{p} already exists; replay never reuses or deletes earlier output")
    cand_dir = views / "public" / task_id / "candidates"
    if not cand_dir.is_dir():
        raise ReplayInfraError(f"no candidates for {task_id}: {cand_dir} is not a directory")
    expected = sorted(p.stem for p in cand_dir.glob("*.json"))

    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        staged = _stage_bundle(Path(bundle))
    except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
        # A missing or corrupt bundle: this verifier's replay fails, not the batch.
        raise ReplayInfraError(f"unreadable bundle {bundle}: {type(e).__name__}: {e}") from e
    no_sources = Path(tempfile.mkdtemp(prefix="rsiv-nosrc-"))
    try:
        argv = [sys.executable, str(RUNNER), str(staged), "--views", str(views), "--task", task_id,
                "--workers", "1", "--out", str(out)]
        timeout = RUNNER_TIMEOUT_BASE_S + RUNNER_TIMEOUT_PER_CANDIDATE_S * len(expected)
        with open(log, "xb") as fh:
            try:
                rc = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT,
                                    env=_child_env(deny_roots, no_sources), timeout=timeout).returncode
            except subprocess.TimeoutExpired as e:
                # The runner is killed; bwrap runs with --die-with-parent, so its sandbox goes too.
                raise ReplayInfraError(f"runner timed out after {timeout:g} s on {task_id} (log {log})") from e
    finally:
        shutil.rmtree(staged, ignore_errors=True)
        shutil.rmtree(no_sources, ignore_errors=True)
    # Rows first: the runner also exits 2 on stale generation, and the rows say why.
    rows = _read_rows(out)
    try:
        bad = [r for r in rows or [] if r.get("error_type") in _INFRA_ERROR_TYPES]
        if bad:
            raise ReplayInfraError(f"{len(bad)}/{len(rows)} rows on {task_id} have error_type="
                                   f"{bad[0]['error_type']}: {bad[0]['error']}")
        if rc != 0 or rows is None:
            raise ReplayInfraError(f"runner exited {rc} on {task_id} (log {log}): {_tail(log)}")
        got = sorted(r["candidate_handle"] for r in rows)
        if got != expected or any(r["task_handle"] != task_id for r in rows):
            raise ReplayInfraError(f"runner candidate handles for {task_id} differ from {cand_dir} "
                                   f"({len(got)} rows, {len(expected)} candidate files)")
        decisions = []
        for r in rows:
            payload = _audited_payload(audit_root, r)
            # The verdict is the audited payload's; the runner row's copy of it must agree.
            verdict = payload["verdict"] if payload is not None else None
            if verdict != r["verdict"]:
                raise ReplayInfraError(f"runner row verdict {r['verdict']!r} differs from the audited payload "
                                       f"verdict {verdict!r} for {r['candidate_handle']} on {task_id}")
            decisions.append(Decision(candidate_id=r["candidate_handle"], verdict=verdict,
                                      execution_status=r["execution_status"], error=r["error"],
                                      payload=payload, wall_ms=r["wall_clock_ms"]))
        return decisions
    except (OSError, KeyError, TypeError, ValueError) as e:
        # A missing or malformed row field or audit file means the runner's output cannot be trusted.
        raise ReplayInfraError(f"unreadable runner output on {task_id}: {type(e).__name__}: {e}") from e


def smoke(bundle: Path, task: Task, deny_roots: list[Path]) -> SmokeResult:
    """Replay `bundle` on the single synthetic smoke candidate; ok iff it completed."""
    tmp = Path(tempfile.mkdtemp(prefix="rsiv-smoke-"))
    try:
        views = build_smoke_views(tmp / "views", task)
        [d] = replay(bundle, task.task_id, views, tmp / "smoke.jsonl", deny_roots)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return SmokeResult(ok=d.execution_status == "completed", verdict=d.verdict, error=d.error)
