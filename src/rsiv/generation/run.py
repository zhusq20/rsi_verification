"""Generate the verifiers of a stage: draw, smoke, repair once, redraw; resumable.

    python -m rsiv.generation.run --stage {pilot,dev,test} --run-dir DIR

Only model-caused outcomes (no code block, a truncated reply, a smoke failure that survives the
repair turn) can make a slot undelivered. When the model's account or the infrastructure fails
instead, the slot gets no VerifierRow, so a later run retries it.

Exit codes: 0 every slot recorded; 2 a model was stopped, or the run dir, the configuration (an
unreadable model registry or proxy YAML included) or the dataset check was refused (nothing
generated); 3 open slots remain (rerun to resume); 4 another generation process holds the run dir;
5 the sandbox preflight failed (no model was called); 6 aborted on an unexpected error; 7 run.json
was written for another run identity; 130 interrupted.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import sys
import tempfile
import threading
import traceback
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import yaml

from rsiv import paths
from rsiv.data.split import SPLIT_PATH, load_split, make_split, stage_tasks
from rsiv.data.vb_dataset import DatasetIntegrityError, Task, load_tasks, verify_dataset
from rsiv.generation.extract import extract_checker, is_cut_off
from rsiv.generation.prompt import PROMPT_TEMPLATE_SHA, build_generation_messages, build_repair_messages
from rsiv.llm import client
from rsiv.llm.client import ChatError, ProxyGates
from rsiv.llm.registry import ModelSpec, Proxy, load_registry, proxy_record
from rsiv.replay import bridge
from rsiv.replay.bridge import ReplayInfraError, default_deny_roots
from rsiv.replay.bundle import write_bundle
from rsiv.replay.run import check_run_dir
from rsiv.replay.sentinels import SOURCES
from rsiv.store import ConfigMismatch, RunStore

CFG_PATH = paths.REPO / "configs/exp_a.yaml"
REGISTRY_PATH = paths.REPO / "configs/models.yaml"
LOCK_NAME = ".generation.lock"
# A draw's model-caused terminal outcomes: each uses up one of the slot's max_redraws + 1 draws.
DRAW_FAILURES = ("truncated", "no_code_block", "smoke_failed")
BAD_REQUEST_STOP = 3   # consecutive bad_request results (any slots) that stop a model
UNDELIVERED_STOP = 3   # consecutive undelivered slots, in completion order, that stop a model
# The exp_a keys that change what a slot of a run dir means; with the prompt template sha and the
# specs of the configured models they form the run identity hashed into run.json.
IDENTITY_KEYS = ("dataset", "seed", "split", "main_models", "second_models", "anchor_model", "stages",
                 "max_redraws")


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


class BadRequest(InfraPause):
    """A non-retryable 4xx other than 403/404. It may be specific to this slot's prompt, so only the
    slot is left open; run_stage stops the model after BAD_REQUEST_STOP consecutive ones."""


class SandboxPreflightError(RuntimeError):
    """The sandbox could not run a known-good checker, so no model was called."""


class ConfigError(RuntimeError):
    """The stage cannot start with this configuration; nothing was generated."""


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
        if e.kind == "bad_request":  # possibly this prompt only: the slot stays open
            raise BadRequest(f"{model.name}: bad_request (HTTP {e.status}) via proxy {model.proxy}") from e
        # model_unavailable, forbidden: the account or the route, never this one slot
        raise StopModel(model.name, f"{e.kind} (HTTP {e.status}) via proxy {model.proxy}") from e


def _set_aside(root: Path) -> None:
    """Rename a bundle dir left by a killed or paused attempt. It is kept, never deleted."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    os.rename(root, root.with_name(f"{root.name}.orphan-{stamp}"))


def generate_slot(model: ModelSpec, task: Task, split: str, slot: int, store: RunStore, chat_fn, smoke_fn,
                  max_redraws: int = 2, *, proxy: Proxy | None = None,
                  deny_roots: list[Path] | None = None, prior: list[dict] | None = None) -> dict:
    """Generate one slot's verifier; append its VerifierRow and return it.

    Every draw is a fresh conversation. A truncated reply (finish_reason "length" or an unclosed
    fence) or one without a closed ```python block ends the draw; otherwise the checker is bundled
    and smoke-run, and a smoke failure gets one repair turn. Each chat call appends a GenerationRow,
    also when a later step raises (outcome "error"). StopModel and InfraPause propagate and leave
    the slot without a VerifierRow. `proxy` is passed to chat_fn unchanged.

    Draws that earlier attempts of the slot completed with a model-caused failure (DRAW_FAILURES,
    read from `prior` GenerationRows, default the store's) count toward the max_redraws + 1 budget
    and toward draws_used; the next draw continues their numbering. A draw cut off by a pause or an
    abort, also mid-repair, does not count. With the budget already spent, the slot is recorded
    undelivered without a call.
    """
    vid = verifier_id(model.name, task.task_id, slot)
    if any(r["verifier_id"] == vid for r in store.rows("verifiers")):
        raise ValueError(f"{vid} already has a VerifierRow; recorded slots are never regenerated")
    earlier = [g for g in (store.rows("generations") if prior is None else prior) if g["verifier_id"] == vid]
    spent = [g for g in earlier if g["outcome"] in DRAW_FAILURES]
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
            "response_blob": None, "reasoning_blob": None, "raw_blob": raw_blob,
            "finish_reason": reply.finish_reason, "tokens_in": reply.tokens_in, "tokens_out": reply.tokens_out,
            "reasoning_tokens": reply.reasoning_tokens, "cached_tokens": reply.cached_tokens,
            "wall_ms": reply.wall_ms, "http_status": reply.http_status, "http_attempts": reply.attempts,
            "proxy": model.proxy, "checker_sha": None, "smoke_ok": None, "smoke_error_blob": None,
            "outcome": None, "error": None, "ts": None, "attempt_id": attempt_id,
        }
        bundle = smoke = None
        try:
            row["response_blob"] = store.put_text(reply.content)
            row["reasoning_blob"] = store.put_text(reply.reasoning_text) if reply.reasoning_text else None
            if reply.finish_reason == "length" or is_cut_off(reply.content):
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
        except InfraPause:
            raise
        except Exception as e:
            # A bug or an I/O failure after the paid call: the call stays on record, the slot stays open.
            row.update(outcome="error", error=f"{type(e).__name__}: {e}"[:300], ts=_utc_now())
            store.append("generations", row)
            raise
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
    budget = max_redraws + 1
    failure = spent[-1]["outcome"] if spent else None
    for d in range(len(spent), budget):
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
    return record(delivered=False, failure_reason=failure, draws_used=max(budget, len(spent)), repaired=False,
                  bundle_path=None, checker_sha=None)


def _stage_models(cfg: dict, spec: dict, registry: dict[str, ModelSpec]) -> list[ModelSpec]:
    groups = {"main": cfg["main_models"], "second": cfg["second_models"], "anchor": [cfg["anchor_model"]]}
    try:
        names = list(dict.fromkeys(n for g in spec["models"] for n in groups[g]))
    except KeyError as e:
        raise ConfigError(f"unknown model group {e.args[0]!r}") from None
    unknown = [n for n in names if n not in registry]
    if unknown:
        raise ConfigError(f"models not in the registry: {unknown}")
    return [registry[n] for n in names]


def run_identity(cfg: dict, models: dict[str, ModelSpec]) -> dict:
    """What a slot of a run dir means: IDENTITY_KEYS of the exp_a config, the prompt template sha and
    the specs of the configured models (main, second, anchor). run.json hashes it and a resume must
    match it; concurrency, replay workers and the review settings are left out, so they can be tuned."""
    names = list(dict.fromkeys([*cfg["main_models"], *cfg["second_models"], cfg["anchor_model"]]))
    specs = {n: None if n not in models else {"request_id": models[n].request_id, "family": models[n].family,
                                              "proxy": models[n].proxy, "params": models[n].params}
             for n in names}
    return {**{k: cfg[k] for k in IDENTITY_KEYS}, "prompt_template_sha": PROMPT_TEMPLATE_SHA, "models": specs}


def _check_split(tasks: list[Task], cfg: dict, split: dict[str, str]) -> None:
    """ConfigError unless the committed split file is exactly make_split of the dataset and config."""
    expected = make_split(tasks, cfg["seed"], cfg["split"]["n_dev"])
    differ = sorted(t for t in set(split) | set(expected) if split.get(t) != expected.get(t))
    if differ:
        raise ConfigError(f"{SPLIT_PATH} differs from make_split(seed={cfg['seed']}, n_dev={cfg['split']['n_dev']}) "
                          f"on {len(differ)} tasks (first: {differ[:3]}); refusing to generate")


def _preflight(task: Task, smoke_fn, deny_roots: list[Path]) -> None:
    """Smoke the always_fail sentinel once, so a broken sandbox costs no model call."""
    with tempfile.TemporaryDirectory(prefix="rsiv-preflight-") as tmp:
        try:
            bundle = write_bundle(Path(tmp) / "always_fail", SOURCES["always_fail"], task,
                                  {"model": "sentinel:always_fail"})
            result = smoke_fn(bundle, task, deny_roots)
        except Exception as e:  # any failure here means the sandbox cannot be trusted
            raise SandboxPreflightError(f"sandbox preflight on {task.task_id}: {type(e).__name__}: {e}") from e
    if not (result.ok and result.verdict == "FAIL"):
        raise SandboxPreflightError(
            f"sandbox preflight on {task.task_id}: the always_fail sentinel gave ok={result.ok} "
            f"verdict={result.verdict} error={result.error}")


def run_stage(stage: str, run_dir: Path, cfg_path: Path | None = None, chat_fn=None, smoke_fn=None, *,
              registry_path: Path | None = None) -> dict:
    """Generate every slot of `stage` that has no VerifierRow in `run_dir`; return a summary.

    Refused before anything is written (ConfigError): an unknown stage, a test-split stage before
    the prompt is frozen, a split file other than make_split's; ConfigMismatch when run.json holds
    another run_identity. Before any model call, one always_fail sentinel smoke checks the sandbox
    (SandboxPreflightError).
    StopModel cancels the model's slots that have not started, and a slot in flight sends no
    further call for it. A model is also stopped after BAD_REQUEST_STOP consecutive bad_request
    results (each leaves its own slot open) and after UNDELIVERED_STOP consecutive undelivered slots
    ("systematic_undelivered"; recorded slots stay recorded). InfraPause leaves its slot open.
    Retries exhausted on a proxy pause that proxy, and a smoke infrastructure error pauses every
    model (the sandbox is shared): paused slots are not started and no further call is sent through
    a paused proxy or while the sandbox is paused; they stay open. Any other exception in a slot
    aborts the invocation: its traceback is printed once, queued slots are cancelled and slots in
    flight send no further call (a call already sent may finish); so does KeyboardInterrupt, which
    is re-raised. Nothing here writes a VerifierRow for an open slot, so rerunning the stage
    resumes exactly the unrecorded slots.
    Summary: slots, already_recorded, delivered and undelivered (this invocation), open_slots
    {verifier_id: reason}, stopped_models {model: reason}, cancelled (the stopped models'
    unrecorded slots), paused_proxies {proxy: reason}, sandbox_paused (reason or None), aborted
    (reason or None).
    """
    cfg = yaml.safe_load(Path(cfg_path or CFG_PATH).read_text())
    if stage not in cfg["stages"]:
        raise ConfigError(f"unknown stage {stage!r}; configured stages: {sorted(cfg['stages'])}")
    spec = cfg["stages"][stage]
    if (stage == "test" or spec["split"] == "test") and cfg.get("prompt_freeze_sha") != PROMPT_TEMPLATE_SHA:
        raise ConfigError(
            f"stage {stage!r} generates on the test split, but configs prompt_freeze_sha "
            f"({cfg.get('prompt_freeze_sha')}) != PROMPT_TEMPLATE_SHA ({PROMPT_TEMPLATE_SHA}); "
            "freeze the prompt first")
    try:  # an unreadable proxy YAML raises a key-free ValueError (registry._load_proxy)
        registry, proxies = load_registry(registry_path or REGISTRY_PATH)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as e:
        raise ConfigError(f"model registry {registry_path or REGISTRY_PATH}: {type(e).__name__}: {e}") from None
    models = _stage_models(cfg, spec, registry)
    unlimited = sorted({m.proxy for m in models} - set(cfg["concurrency"]))
    if unlimited:
        raise ConfigError(f"no concurrency limit configured for proxies {unlimited}")
    all_tasks, split = load_tasks(paths.DATA_DIR / "hf"), load_split()
    _check_split(all_tasks, cfg, split)
    tasks = stage_tasks(stage, cfg, all_tasks, split)

    run_dir = Path(run_dir).absolute()
    store = RunStore(run_dir)
    # Keys and base URLs stay out of run.json. Only the identity is hashed: a changed prompt, dataset,
    # split, model list, stage or redraw budget needs a new run dir; concurrency can be tuned.
    store.init({
        "exp_a": {k: v for k, v in cfg.items() if k != "prompt_freeze_sha"},
        "prompt_template_sha": PROMPT_TEMPLATE_SHA,
        "models": {n: {"request_id": m.request_id, "family": m.family, "proxy": m.proxy, "params": m.params}
                   for n, m in registry.items()},
    }, identity=run_identity(cfg, registry))
    store.append("stages", {"stage": stage, "git_head": paths.git_head(), "prompt_template_sha": PROMPT_TEMPLATE_SHA,
                            "started_at": _utc_now(), "proxies": proxy_record(proxies, {m.proxy for m in models})})

    done = {r["verifier_id"] for r in store.rows("verifiers")}
    # Slot-major, models innermost: consecutive slots rotate across proxies.
    slots = [(m, t, s, verifier_id(m.name, t.task_id, s)) for s in range(spec["k"]) for t in tasks for m in models]
    pending = [x for x in slots if x[3] not in done]
    prior: dict[str, list[dict]] = defaultdict(list)  # read once: a slot's earlier attempts, for its draw budget
    for g in store.rows("generations"):
        prior[g["verifier_id"]].append(g)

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
    aborted: dict[str, str] = {}         # "reason" -> why this invocation sends nothing more
    lock = threading.Lock()              # guards the streak counters below
    bad_requests: dict[str, int] = defaultdict(int)  # model -> consecutive bad_request results
    undelivered: dict[str, int] = defaultdict(int)   # model -> consecutive undelivered slots

    def blocked(model: ModelSpec) -> str | None:
        if "reason" in aborted:
            return f"aborted: {aborted['reason']}"
        if "paused" in sandbox:
            return f"sandbox paused: {sandbox['paused']}"
        if model.proxy in paused_proxies:
            return f"proxy {model.proxy} paused: {paused_proxies[model.proxy]}"
        return None

    def gated_chat(proxy, model, messages):
        with gates.hold(model.proxy):
            if why := blocked(model):  # a slot already in flight sends nothing more after a pause or abort
                raise InfraPause(f"call not sent, {why}")
            if model.name in stopped:
                raise StopModel(model.name, stopped[model.name])
            try:
                result = chat(proxy, model, messages)
            except ChatError as e:
                # Set while the gate is still held: no call queued on this proxy goes out after it.
                if e.kind == "exhausted":
                    paused_proxies.setdefault(model.proxy, f"{model.name}: {e}")
                elif e.kind == "bad_request":
                    with lock:
                        bad_requests[model.name] += 1
                        if bad_requests[model.name] >= BAD_REQUEST_STOP:
                            stopped.setdefault(model.name, f"{BAD_REQUEST_STOP} consecutive bad_request results "
                                                           f"(last HTTP {e.status}) via proxy {model.proxy}")
                raise
            with lock:
                bad_requests[model.name] = 0
            return result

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
        vid = verifier_id(m.name, t.task_id, s)
        try:
            row = generate_slot(m, t, spec["split"], s, store, gated_chat, watched_smoke, cfg["max_redraws"],
                                proxy=proxies[m.proxy], deny_roots=deny, prior=prior.get(vid, []))
        except StopModel as e:
            stopped.setdefault(m.name, e.reason)  # seen by every worker's next slot
            raise
        except InfraPause:
            raise
        except Exception as e:  # a bug or an unexpected I/O failure is no slot's doing: stop spending
            with lock:
                first = "reason" not in aborted
                aborted.setdefault("reason", f"{vid}: {type(e).__name__}: {e}")
            if first:
                traceback.print_exception(e)
            raise
        with lock:
            if row["delivered"]:
                undelivered[m.name] = 0
            else:
                undelivered[m.name] += 1
                if undelivered[m.name] >= UNDELIVERED_STOP:
                    stopped.setdefault(m.name, f"systematic_undelivered: {UNDELIVERED_STOP} consecutive undelivered "
                                               f"slots (last: {row['failure_reason']})")
        return row

    counts = {"delivered": 0, "undelivered": 0}
    open_slots: dict[str, str] = {}
    cancelled: list[str] = []
    if pending:
        with ThreadPoolExecutor(max_workers=sum(cfg["concurrency"].values())) as ex:
            futures = {ex.submit(work, m, t, s): vid for m, t, s, vid in pending}
            try:
                for n, f in enumerate(as_completed(futures), 1):
                    vid = futures[f]
                    if f.cancelled():
                        open_slots[vid] = status = f"not started, aborted: {aborted.get('reason')}"
                    else:
                        try:
                            row = f.result()
                        except StopModel as e:
                            cancelled.append(vid)
                            status = f"cancelled, model stopped: {e.reason}"
                        except InfraPause as e:
                            open_slots[vid] = status = e.reason
                        except Exception as e:  # work() set the abort reason: no queued slot starts
                            open_slots[vid] = status = f"{type(e).__name__}: {e}"
                            for queued in futures:
                                queued.cancel()
                        else:
                            if row is None:
                                cancelled.append(vid)
                                status = "cancelled, model stopped"
                            else:
                                counts["delivered" if row["delivered"] else "undelivered"] += 1
                                status = "delivered" if row["delivered"] else f"undelivered ({row['failure_reason']})"
                    print(f"[{n}/{len(pending)}] {vid}: {status}", file=sys.stderr, flush=True)
            except BaseException:  # KeyboardInterrupt: in-flight slots stop at their next call
                aborted.setdefault("reason", "interrupted")
                ex.shutdown(wait=False, cancel_futures=True)
                raise
    return {"stage": stage, "run_dir": str(run_dir), "slots": len(slots),
            "already_recorded": len(slots) - len(pending), **counts,
            "open_slots": dict(sorted(open_slots.items())),
            "stopped_models": dict(sorted(stopped.items())),
            "cancelled": sorted(cancelled),
            "paused_proxies": dict(sorted(paused_proxies.items())),
            "sandbox_paused": sandbox.get("paused"),
            "aborted": aborted.get("reason")}


def exit_code(summary: dict) -> int:
    """Print what is left to do. 0: all recorded; 2: a model was stopped; 3: only open slots remain;
    6: aborted on an unexpected error (takes precedence)."""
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
    if summary.get("aborted"):
        print(f"aborted on an unexpected error: {summary['aborted']}; fix the cause, then rerun to resume")
        code = 6
    return code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rsiv.generation.run", description=__doc__.splitlines()[0])
    ap.add_argument("--stage", required=True, choices=["pilot", "dev", "test"])
    ap.add_argument("--run-dir", required=True, type=Path)
    args = ap.parse_args(argv)
    try:  # the run dir must be under runs/, a deny root of every sandbox (and where replay looks)
        run_dir = check_run_dir(args.run_dir)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_path = run_dir / LOCK_NAME
    with open(lock_path, "a") as lock:
        # RunStore repairs torn table tails assuming one writer process per run dir.
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"another generation process holds {lock_path}; not starting", file=sys.stderr)
            return 4
        try:
            verify_dataset(paths.DATA_DIR / "hf")
        except (DatasetIntegrityError, OSError, ValueError) as e:
            print(f"dataset check failed: {e}; nothing was generated", file=sys.stderr)
            return 2
        try:
            summary = run_stage(args.stage, run_dir)
        except SandboxPreflightError as e:
            print(f"{e}; no model was called", file=sys.stderr)
            return 5
        except ConfigMismatch as e:
            print(f"{e}; use a new run dir, or restore the configuration this one was started with",
                  file=sys.stderr)
            return 7
        except ConfigError as e:
            print(f"{e}; nothing was generated", file=sys.stderr)
            return 2
        except KeyboardInterrupt:
            print("interrupted: no new draw, repair or slot was started after it; calls already in flight "
                  "finished; unrecorded slots stay open, rerun to resume", file=sys.stderr)
            return 130
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return exit_code(summary)


if __name__ == "__main__":
    sys.exit(main())
