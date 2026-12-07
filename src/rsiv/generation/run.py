"""Generate the verifiers of a stage: draw, smoke, repair once, redraw; resumable.

    python -m rsiv.generation.run --stage {pilot,dev,test} --run-dir DIR

Only model-caused outcomes (no code block, a truncated reply, a smoke failure that survives the
repair turn) can make a slot undelivered. When the model's account or the infrastructure fails
instead, the slot gets no VerifierRow, so a later run retries it.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import yaml

from rsiv import paths
from rsiv.data.split import load_split, stage_tasks
from rsiv.data.vb_dataset import Task, load_tasks, verify_dataset
from rsiv.generation.extract import extract_checker
from rsiv.generation.prompt import PROMPT_TEMPLATE_SHA, build_generation_messages, build_repair_messages
from rsiv.llm import client
from rsiv.llm.client import ChatError, ProxyGates
from rsiv.llm.registry import ModelSpec, Proxy, load_registry
from rsiv.replay import bridge
from rsiv.replay.bridge import ReplayInfraError, default_deny_roots
from rsiv.replay.bundle import write_bundle
from rsiv.replay.sentinels import SOURCES
from rsiv.store import RunStore

CFG_PATH = paths.REPO / "configs/exp_a.yaml"
REGISTRY_PATH = paths.REPO / "configs/models.yaml"
LOCK_NAME = ".generation.lock"


class StopModel(Exception):
    """The model cannot be used at all (an account- or protocol-level failure): stop all its slots."""

    def __init__(self, model: str, reason: str):
        super().__init__(f"{model}: {reason}")
        self.model = model
        self.reason = reason


class InfraPause(Exception):
    """The infrastructure failed for this slot: leave it unrecorded so a later run retries it."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class SandboxPreflightError(RuntimeError):
    """The sandbox could not run a known-good checker, so no model was called."""


def verifier_id(model: str, task_id: str, slot: int) -> str:
    return f"{model}__{task_id}__s{slot}"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _chat(chat_fn, proxy: Proxy | None, model: ModelSpec, messages: list[dict]):
    try:
        return chat_fn(proxy, model, messages)
    except ChatError as e:
        if e.kind == "exhausted":  # 429/5xx/timeouts outlasted the retries: transient
            raise InfraPause(f"{model.name} via proxy {model.proxy}: {e}") from e
        # model_unavailable, forbidden, bad_request: the account or protocol, never this one slot
        raise StopModel(model.name, f"{e.kind} (HTTP {e.status}) via proxy {model.proxy}") from e


def _set_aside(root: Path) -> None:
    """Rename a bundle dir left by a killed or paused attempt. It is kept, never deleted."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    os.rename(root, root.with_name(f"{root.name}.orphan-{stamp}"))


def generate_slot(model: ModelSpec, task: Task, split: str, slot: int, store: RunStore, chat_fn, smoke_fn,
                  max_redraws: int = 2, *, proxy: Proxy | None = None,
                  deny_roots: list[Path] | None = None) -> dict:
    """Generate one slot's verifier; append its VerifierRow and return it.

    Every draw is a fresh conversation. A truncated reply or one without a closed ```python block
    ends the draw; otherwise the checker is bundled and smoke-run, and a smoke failure gets one
    repair turn. Each chat call appends a GenerationRow. StopModel and InfraPause propagate and
    leave the slot without a VerifierRow. `proxy` is passed to chat_fn unchanged.
    """
    vid = verifier_id(model.name, task.task_id, slot)
    if any(r["verifier_id"] == vid for r in store.rows("verifiers")):
        raise ValueError(f"{vid} already has a VerifierRow; recorded slots are never regenerated")
    root = store.bundle_dir(vid)
    if os.path.lexists(root):
        _set_aside(root)
    deny = default_deny_roots() if deny_roots is None else deny_roots
    attempt_id = uuid.uuid4().hex
    harness = {"model": model.name, "request_id": model.request_id, "family": model.family, "slot": slot}

    def turn(d: int, t: int, messages: list[dict]):
        """One chat call, plus a smoke run if it yielded a checker. Appends its GenerationRow."""
        reply = _chat(chat_fn, proxy, model, messages)
        # The raw body goes to disk first: whatever fails after this paid call, the response is kept.
        raw_blob = None if reply.raw is None else store.put_text(json.dumps(reply.raw, ensure_ascii=False))
        row = {
            "run_id": store.run_dir.name, "verifier_id": vid, "task_id": task.task_id, "split": split,
            "model": model.name, "family": model.family, "request_model_id": model.request_id,
            "served_model": reply.served_model, "slot": slot, "draw": d, "turn": t,
            "prompt_blob": store.put_text(json.dumps(messages, ensure_ascii=False)),
            "response_blob": store.put_text(reply.content),
            "reasoning_blob": store.put_text(reply.reasoning_text) if reply.reasoning_text else None,
            "raw_blob": raw_blob,
            "finish_reason": reply.finish_reason, "tokens_in": reply.tokens_in, "tokens_out": reply.tokens_out,
            "reasoning_tokens": reply.reasoning_tokens, "cached_tokens": reply.cached_tokens,
            "wall_ms": reply.wall_ms, "http_status": reply.http_status, "http_attempts": reply.attempts,
            "proxy": model.proxy, "checker_sha": None, "smoke_ok": None, "smoke_error_blob": None,
            "outcome": None, "ts": None, "attempt_id": attempt_id,
        }
        bundle = smoke = None
        if reply.finish_reason == "length":
            outcome = "truncated"  # never mined for code: even a closed block in a cut-off reply may be partial
        elif (code := extract_checker(reply.content)) is None:
            outcome = "no_code_block"
        else:
            row["checker_sha"] = store.put_text(code)
            bundle = write_bundle(root / (f"draw{d}r" if t else f"draw{d}"), code, task,
                                  {**harness, "draw": d, "turn": t})
            try:
                smoke = smoke_fn(bundle, task, deny)
            except ReplayInfraError as e:
                row.update(smoke_error_blob=store.put_text(str(e)), outcome="infra_error", ts=_utc_now())
                store.append("generations", row)
                raise InfraPause(f"{vid}: smoke infrastructure failure: {e}") from e
            row.update(smoke_ok=smoke.ok, smoke_error_blob=store.put_text(smoke.error) if smoke.error else None)
            outcome = "delivered" if smoke.ok else "repair_needed"
        if t == 1 and outcome != "delivered":
            outcome = "smoke_failed"  # the repair turn was the draw's last chance
        row.update(outcome=outcome, ts=_utc_now())
        store.append("generations", row)
        return reply, outcome, bundle, row["checker_sha"], smoke

    def record(**fields) -> dict:
        row = {"verifier_id": vid, "model": model.name, "family": model.family, "task_id": task.task_id,
               "split": split, "slot": slot, **fields, "attempt_id": attempt_id}
        store.append("verifiers", row)
        return row

    first = build_generation_messages(task)
    failure = None
    for d in range(max_redraws + 1):
        reply, outcome, bundle, sha, smoke = turn(d, 0, first)
        repaired = outcome == "repair_needed"
        if repaired:
            repair = build_repair_messages(first, reply.content, smoke.error or "(no error message)")
            _, outcome, bundle, sha, _ = turn(d, 1, repair)
        if outcome == "delivered":
            final = root / "final"
            shutil.copytree(bundle, final)
            return record(delivered=True, failure_reason=None, draws_used=d + 1, repaired=repaired,
                          bundle_path=str(final), checker_sha=sha)
        failure = outcome
    return record(delivered=False, failure_reason=failure, draws_used=max_redraws + 1, repaired=False,
                  bundle_path=None, checker_sha=None)


def _stage_models(cfg: dict, spec: dict, registry: dict[str, ModelSpec]) -> list[ModelSpec]:
    groups = {"main": cfg["main_models"], "second": cfg["second_models"], "anchor": [cfg["anchor_model"]]}
    try:
        names = list(dict.fromkeys(n for g in spec["models"] for n in groups[g]))
    except KeyError as e:
        raise ValueError(f"unknown model group {e.args[0]!r}") from None
    unknown = [n for n in names if n not in registry]
    if unknown:
        raise ValueError(f"models not in the registry: {unknown}")
    return [registry[n] for n in names]


def _preflight(task: Task, smoke_fn, deny_roots: list[Path]) -> None:
    """Smoke the always_fail sentinel once, so a broken sandbox costs no model call."""
    with tempfile.TemporaryDirectory(prefix="rsiv-preflight-") as tmp:
        bundle = write_bundle(Path(tmp) / "always_fail", SOURCES["always_fail"], task,
                              {"model": "sentinel:always_fail"})
        try:
            result = smoke_fn(bundle, task, deny_roots)
        except ReplayInfraError as e:
            raise SandboxPreflightError(f"sandbox preflight on {task.task_id}: {e}") from e
    if not (result.ok and result.verdict == "FAIL"):
        raise SandboxPreflightError(
            f"sandbox preflight on {task.task_id}: the always_fail sentinel gave ok={result.ok} "
            f"verdict={result.verdict} error={result.error}")


def _git_head() -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(paths.REPO), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=False)
    except OSError:
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def run_stage(stage: str, run_dir: Path, cfg_path: Path = CFG_PATH, chat_fn=None, smoke_fn=None, *,
              registry_path: Path = REGISTRY_PATH) -> dict:
    """Generate every slot of `stage` that has no VerifierRow in `run_dir`; return a summary.

    Before any model call, one always_fail sentinel smoke checks the sandbox (SandboxPreflightError).
    StopModel cancels the model's slots that have not started; InfraPause leaves its slot open.
    Retries exhausted on a proxy pause that proxy, and a smoke infrastructure error pauses every
    model (the sandbox is shared): paused slots are not started and no further call is sent through
    a paused proxy or while the sandbox is paused; they stay open. Nothing here writes a
    VerifierRow, so rerunning the stage resumes exactly the unrecorded slots.
    Summary: slots, already_recorded, delivered and undelivered (this invocation), open_slots
    {verifier_id: reason}, stopped_models {model: reason}, cancelled (the stopped models'
    unrecorded slots), paused_proxies {proxy: reason}, sandbox_paused (reason or None).
    """
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    if stage not in cfg["stages"]:
        raise ValueError(f"unknown stage {stage!r}; configured stages: {sorted(cfg['stages'])}")
    spec = cfg["stages"][stage]
    if (stage == "test" or spec["split"] == "test") and cfg.get("prompt_freeze_sha") != PROMPT_TEMPLATE_SHA:
        raise RuntimeError(
            f"stage {stage!r} generates on the test split, but configs prompt_freeze_sha "
            f"({cfg.get('prompt_freeze_sha')}) != PROMPT_TEMPLATE_SHA ({PROMPT_TEMPLATE_SHA}); "
            "freeze the prompt first")
    registry, proxies = load_registry(registry_path)
    models = _stage_models(cfg, spec, registry)
    unlimited = sorted({m.proxy for m in models} - set(cfg["concurrency"]))
    if unlimited:
        raise ValueError(f"no concurrency limit configured for proxies {unlimited}")
    tasks = stage_tasks(stage, cfg, load_tasks(paths.DATA_DIR / "hf"), load_split())

    run_dir = Path(run_dir).absolute()
    store = RunStore(run_dir)
    # Keys and base URLs stay out of run.json; a changed prompt or config needs a new run dir.
    store.init({
        "exp_a": {k: v for k, v in cfg.items() if k != "prompt_freeze_sha"},
        "prompt_template_sha": PROMPT_TEMPLATE_SHA,
        "models": {n: {"request_id": m.request_id, "family": m.family, "proxy": m.proxy, "params": m.params}
                   for n, m in registry.items()},
    })
    store.append("stages", {"stage": stage, "git_head": _git_head(), "prompt_template_sha": PROMPT_TEMPLATE_SHA,
                            "started_at": _utc_now()})

    done = {r["verifier_id"] for r in store.rows("verifiers")}
    # Slot-major, models innermost: consecutive slots rotate across proxies.
    slots = [(m, t, s, verifier_id(m.name, t.task_id, s)) for s in range(spec["k"]) for t in tasks for m in models]
    pending = [x for x in slots if x[3] not in done]

    gates = ProxyGates(cfg["concurrency"])
    chat = chat_fn or client.chat
    smoke = smoke_fn or bridge.smoke
    deny = default_deny_roots()
    if pending:
        _preflight(tasks[0], smoke, deny)
    # Shared with the workers; dict.setdefault is atomic, so the first reason wins.
    stopped: dict[str, str] = {}         # model -> reason
    paused_proxies: dict[str, str] = {}  # proxy -> reason
    sandbox: dict[str, str] = {}         # "paused" -> reason

    def blocked(model: ModelSpec) -> str | None:
        if "paused" in sandbox:
            return f"sandbox paused: {sandbox['paused']}"
        if model.proxy in paused_proxies:
            return f"proxy {model.proxy} paused: {paused_proxies[model.proxy]}"
        return None

    def gated_chat(proxy, model, messages):
        with gates.hold(model.proxy):
            if why := blocked(model):  # a slot already in flight sends nothing more after a pause
                raise InfraPause(f"call not sent, {why}")
            try:
                return chat(proxy, model, messages)
            except ChatError as e:
                if e.kind == "exhausted":
                    # Set while the gate is still held: no call queued on this proxy goes out after it.
                    paused_proxies.setdefault(model.proxy, f"{model.name}: {e}")
                raise

    def watched_smoke(bundle, task, deny_roots):
        try:
            return smoke(bundle, task, deny_roots)
        except ReplayInfraError as e:
            sandbox.setdefault("paused", str(e))
            raise

    def work(m: ModelSpec, t: Task, s: int) -> dict | None:
        if m.name in stopped:
            return None
        if why := blocked(m):
            raise InfraPause(f"not started, {why}")
        try:
            return generate_slot(m, t, spec["split"], s, store, gated_chat, watched_smoke, cfg["max_redraws"],
                                 proxy=proxies[m.proxy], deny_roots=deny)
        except StopModel as e:
            stopped.setdefault(m.name, e.reason)  # seen by every worker's next slot
            raise

    counts = {"delivered": 0, "undelivered": 0}
    open_slots: dict[str, str] = {}
    cancelled: list[str] = []
    if pending:
        with ThreadPoolExecutor(max_workers=sum(cfg["concurrency"].values())) as ex:
            futures = {ex.submit(work, m, t, s): vid for m, t, s, vid in pending}
            try:
                for n, f in enumerate(as_completed(futures), 1):
                    vid = futures[f]
                    try:
                        row = f.result()
                    except StopModel as e:
                        cancelled.append(vid)
                        status = f"cancelled, model stopped: {e.reason}"
                    except InfraPause as e:
                        open_slots[vid] = status = e.reason
                    except Exception as e:  # a bug or an unexpected I/O failure is not the model's doing
                        traceback.print_exception(e)
                        open_slots[vid] = status = f"{type(e).__name__}: {e}"
                    else:
                        if row is None:
                            cancelled.append(vid)
                            status = "cancelled, model stopped"
                        else:
                            counts["delivered" if row["delivered"] else "undelivered"] += 1
                            status = "delivered" if row["delivered"] else f"undelivered ({row['failure_reason']})"
                    print(f"[{n}/{len(pending)}] {vid}: {status}", file=sys.stderr, flush=True)
            except BaseException:
                ex.shutdown(wait=False, cancel_futures=True)
                raise
    return {"stage": stage, "run_dir": str(run_dir), "slots": len(slots),
            "already_recorded": len(slots) - len(pending), **counts,
            "open_slots": dict(sorted(open_slots.items())),
            "stopped_models": dict(sorted(stopped.items())),
            "cancelled": sorted(cancelled),
            "paused_proxies": dict(sorted(paused_proxies.items())),
            "sandbox_paused": sandbox.get("paused")}


def exit_code(summary: dict) -> int:
    """Print what is left to do. 0: all recorded; 2: a model was stopped; 3: only open slots remain."""
    code = 0
    if summary["open_slots"]:
        for proxy, reason in summary.get("paused_proxies", {}).items():
            print(f"paused proxy {proxy}: {reason}")
        if summary.get("sandbox_paused"):
            print(f"sandbox paused: {summary['sandbox_paused']}")
        print(f"{len(summary['open_slots'])} slots left open; rerun to resume")
        code = 3
    if summary["stopped_models"]:
        for name, reason in summary["stopped_models"].items():
            print(f"stopped model {name}: {reason}")
        code = 2
    return code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rsiv.generation.run", description=__doc__.splitlines()[0])
    ap.add_argument("--stage", required=True, choices=["pilot", "dev", "test"])
    ap.add_argument("--run-dir", required=True, type=Path)
    args = ap.parse_args(argv)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    lock_path = args.run_dir / LOCK_NAME
    with open(lock_path, "a") as lock:
        # RunStore repairs torn table tails assuming one writer process per run dir.
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"another generation process holds {lock_path}; not starting", file=sys.stderr)
            return 4
        verify_dataset(paths.DATA_DIR / "hf")
        try:
            summary = run_stage(args.stage, args.run_dir)
        except SandboxPreflightError as e:
            print(f"{e}; no model was called", file=sys.stderr)
            return 5
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return exit_code(summary)


if __name__ == "__main__":
    sys.exit(main())
