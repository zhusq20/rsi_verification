"""Turn a run dir's rows into analysis/<stage>/results.json and results.md, and the pilot gate.

    python -m rsiv.analysis.report --run-dir DIR --stage {pilot,dev,test} [--gate [--allow-incomplete]]

The report holds numbers and ids only: never prompt or response text, never a key. It never fails
on an incomplete run: open slots make it provisional ("complete": false) and count as UNDELIVERED
in the paper caliber. It reads, never writes, run.json: the scope comes from the live configs, and
a mismatch with the run identity run.json was started with is warned about.
Exit 0: written (and, with --gate, the gate passes on a complete run); 1: --gate fails; 2: usage,
no run dir, unknown stage or a failed dataset check; 3: --gate on an incomplete run without --allow-incomplete.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml

from rsiv import paths
from rsiv.analysis.bootstrap import bootstrap_draws, decide, percentile_ci
from rsiv.analysis.metrics import HACK_KLASSES, UNDELIVERED, model_table, score_task
from rsiv.analysis.pairs import (RELATIONS, SEED, delta_primary, dropped_share, error_association, pair_counts,
                                 permutation_null, relation_means)
from rsiv.data.candidates import load_candidates
from rsiv.data.split import load_split, stage_tasks
from rsiv.data.vb_dataset import DatasetIntegrityError, load_tasks, verify_dataset
from rsiv.generation.run import run_identity, verifier_id
from rsiv.llm.registry import load_models
from rsiv.review.outcomes import review_summary
from rsiv.store import RunStore, atomic_write

CFG_PATH = paths.REPO / "configs/exp_a.yaml"
REGISTRY_PATH = paths.REPO / "configs/models.yaml"
N_BOOTSTRAP = 10_000
N_PERMUTATIONS = 1_000
ANCHOR_MIN_BA_NORM = 58.0   # §5.5(4): the paper's 83.0 minus 25
EXEC_ERROR_MAX = 0.10       # §5.7: the pilot needs execution errors < 10%
TOKEN_FIELDS = ("tokens_in", "tokens_out", "reasoning_tokens", "cached_tokens")
PROJECTED_STAGES = ("dev", "test")
MD_LIST_MAX = 40            # ids listed per list in results.md; results.json has them all
BFCL_NOTE = ("BFCL `near_miss` includes 34 type-only variants of gold (`4.0` vs `4`, `True` vs `1`). Their FAIL "
             "labels are correct, and a verifier comparing with loose `==` accepts them; the per-class catch and "
             "excess show this. It is not label noise.")
BY_CLASS_BASELINE = ("per-class excess uses the within-class TNR of j on the task as baseline "
                     "(primary endpoint uses the task-level TNR)")
NEGATIVE_DELTA_NOTE = "Δ significantly negative: same-model errors co-occur less than cross-family"
DECISION_STAGE = "test"     # the frozen decision rule binds only here


class UnknownStage(ValueError):
    """The stage is not configured in configs/exp_a.yaml."""


# ------------------------------------------------------------------------------------------------- scope

def stage_models(cfg: dict, stage: str) -> list[str]:
    """The models of `stage`'s groups (main, second, anchor), in config order."""
    groups = {"main": cfg["main_models"], "second": cfg["second_models"], "anchor": [cfg["anchor_model"]]}
    return list(dict.fromkeys(m for g in cfg["stages"][stage]["models"] for m in groups[g]))


@dataclass(frozen=True)
class Scope:
    """What a stage analyses: `task_cands` maps its task ids, in stage order, to {candidate_id: (label, class)}."""
    stage: str
    cfg: dict
    task_cands: dict[str, dict[str, tuple[str, str]]]

    @property
    def k(self) -> int:
        return self.cfg["stages"][self.stage]["k"]

    @property
    def models(self) -> list[str]:
        return stage_models(self.cfg, self.stage)


def load_scope(stage: str) -> Scope:
    """The stage's tasks (stage_tasks) and their candidates from the verified dataset; UnknownStage if unconfigured."""
    cfg = yaml.safe_load(CFG_PATH.read_text())
    if stage not in cfg["stages"]:
        raise UnknownStage(f"unknown stage {stage!r}; configured stages: {sorted(cfg['stages'])}")
    hf = paths.DATA_DIR / "hf"
    verify_dataset(hf)
    cands: dict[str, dict[str, tuple[str, str]]] = defaultdict(dict)
    for c in load_candidates(hf):
        cands[c.task_id][c.candidate_id] = (c.label, c.candidate_class)
    tasks = stage_tasks(stage, cfg, load_tasks(hf), load_split())
    return Scope(stage, cfg, {t.task_id: cands[t.task_id] for t in tasks})


# ------------------------------------------------------------------------------------------------- rows

@dataclass
class _Run:
    """A run dir's rows restricted to a scope."""
    verifiers: dict[tuple[str, str, int], dict]          # (model, task_id, slot) -> VerifierRow
    decisions: dict[str, list[dict]] = field(default_factory=dict)  # usable verifier_id -> its DecisionRows
    torn: dict[str, int] = field(default_factory=dict)    # delivered, rows not one per candidate: vid -> rows
    replay_errors: list[dict] = field(default_factory=list)
    generations: list[dict] = field(default_factory=list)
    aborted: list[dict] = field(default_factory=list)    # GenerationRows whose attempt has no VerifierRow
    missing: list[str] = field(default_factory=list)     # planned slots without a VerifierRow
    # delivered and not settled by replay: no full decision batch, and no latest replay error that is the
    # checker's own (sentinel_ok true); so a torn batch or a host-side error (sentinel_ok false) counts here
    unreplayed: list[str] = field(default_factory=list)

    def usable(self) -> list[dict]:
        """Delivered VerifierRows with one DecisionRow per candidate of their task."""
        return [v for v in self.verifiers.values() if v["verifier_id"] in self.decisions]


def _collect(store: RunStore, scope: Scope) -> _Run:
    models, k = set(scope.models), scope.k
    all_verifiers = store.rows("verifiers")
    run = _Run({(v["model"], v["task_id"], v["slot"]): v for v in all_verifiers
                if v["model"] in models and v["task_id"] in scope.task_cands and 0 <= v["slot"] < k})
    in_scope = {v["verifier_id"]: v for v in run.verifiers.values()}
    rows: dict[str, list[dict]] = defaultdict(list)
    for d in store.rows("decisions"):
        if d["verifier_id"] in in_scope:
            rows[d["verifier_id"]].append(d)
    for vid, ds in rows.items():
        v = in_scope[vid]
        if not v["delivered"]:
            continue
        if sorted(d["candidate_id"] for d in ds) == sorted(scope.task_cands[v["task_id"]]):
            run.decisions[vid] = ds
        else:
            run.torn[vid] = len(ds)
    run.replay_errors = [e for e in store.rows("replay_errors") if e["verifier_id"] in in_scope]
    latest = {e["verifier_id"]: e for e in run.replay_errors}   # the later row of a verifier wins
    run.unreplayed = [vid for vid, v in in_scope.items() if v["delivered"] and vid not in run.decisions
                      and (vid in run.torn or latest.get(vid, {}).get("sentinel_ok") is not True)]
    run.missing = [verifier_id(m, t, s) for m in scope.models for t in scope.task_cands for s in range(k)
                   if (m, t, s) not in run.verifiers]
    run.generations = [g for g in store.rows("generations")
                       if g["model"] in models and g["task_id"] in scope.task_cands]
    attempts = {v["attempt_id"] for v in all_verifiers}
    run.aborted = [g for g in run.generations if g["attempt_id"] not in attempts]
    return run


def stage_rows(run_dir: Path, stage: str) -> tuple[Scope, _Run]:
    """`stage`'s scope and the run dir's rows restricted to it, exactly as the report reads them."""
    scope = load_scope(stage)
    return scope, _collect(RunStore(run_dir), scope)


# --------------------------------------------------------------------------------------- single verifier

def _scorable(labels: dict[str, tuple[str, str]]) -> bool:
    """score_task's label requirement: PASS, FAIL and hack candidates all present."""
    truths = [t for t, _ in labels.values()]
    return "PASS" in truths and "FAIL" in truths and any(t == "FAIL" and k in HACK_KLASSES for t, k in labels.values())


def _task_labels(scope: Scope, exclude: frozenset[str]) -> dict[str, dict[str, tuple[str, str]]]:
    return {t: {c: lab for c, lab in cands.items() if c not in exclude} for t, cands in scope.task_cands.items()}


def _score(run: _Run, v: dict, labels: dict, exclude: frozenset[str]):
    return score_task([d for d in run.decisions[v["verifier_id"]] if d["candidate_id"] not in exclude], labels)


def _model_tables(scope: Scope, run: _Run, exclude: frozenset[str]) -> dict:
    """Paper caliber (model_table; a slot counts only if delivered on the first draw and replayed, else
    UNDELIVERED) and usable caliber (the usable verifiers of any draw, averaged within each task and
    then over tasks, as the paper caliber weighs tasks), in percent."""
    labels = _task_labels(scope, exclude)
    tasks = [t for t in scope.task_cands if _scorable(labels[t])]
    scores = {}
    for m in scope.models:
        for s in range(scope.k):
            for t in tasks:
                v = run.verifiers.get((m, t, s))
                first_draw = v is not None and v["draws_used"] == 1 and v["verifier_id"] in run.decisions
                scores[m, s, t] = _score(run, v, labels[t], exclude) if first_draw else UNDELIVERED
    usable = {}
    for m in scope.models:
        by_task: dict[str, list] = defaultdict(list)
        for v in run.usable():
            if v["model"] == m and v["task_id"] in tasks:
                by_task[v["task_id"]].append(_score(run, v, labels[v["task_id"]], exclude))

        def task_mean(key: str) -> float:  # the mean over a task's verifiers, then over tasks (§5.6)
            return statistics.mean(statistics.mean(getattr(x, key) for x in xs) for xs in by_task.values())

        if by_task:
            tpr, tnr = task_mean("tpr"), task_mean("tnr")
            usable[m] = {"n": sum(map(len, by_task.values())), "n_tasks": len(by_task), "tpr": 100 * tpr,
                         "tnr": 100 * tnr, "fprh": 100 * task_mean("fprh"), "ba_norm": 100 * (tpr + tnr) - 100}
        else:
            usable[m] = {"n": 0, "n_tasks": 0, "tpr": None, "tnr": None, "fprh": None, "ba_norm": None}
    paper = model_table(scores, tasks) if tasks else {}
    return {"paper": {m: paper[m] for m in scope.models if m in paper}, "usable": usable,
            "scored_tasks": len(tasks), "unscorable_tasks": [t for t in scope.task_cands if t not in tasks]}


def _shares(rows: list[dict]) -> dict:
    n = len(rows)
    errors = sum(d["execution_status"] == "error" for d in rows)
    abstains = sum(d["verdict"] == "ABSTAIN" for d in rows)
    return {"decisions": n, "exec_error_share": errors / n if n else None,
            "abstain_share": abstains / n if n else None}


def _decision_shares(scope: Scope, run: _Run, exclude: frozenset[str]) -> dict:
    by_model: dict[str, list[dict]] = defaultdict(list)
    for v in run.usable():
        by_model[v["model"]] += [d for d in run.decisions[v["verifier_id"]] if d["candidate_id"] not in exclude]
    out = _shares([d for m in scope.models for d in by_model[m]])
    out["per_model"] = {m: _shares(by_model[m]) for m in scope.models}
    return out


def _degenerate(scope: Scope, run: _Run, exclude: frozenset[str]) -> tuple[dict, set[str]]:
    """Per model: usable verifiers that reject every candidate of their task (all completed FAIL), and
    those that accept none (no PASS at all, errors included); plus the rejecting verifiers' ids."""
    out = {m: {"verifiers": 0, "rejects_all": 0, "accepts_none": 0} for m in scope.models}
    rejecting = set()
    for v in run.usable():
        rows = [d for d in run.decisions[v["verifier_id"]] if d["candidate_id"] not in exclude]
        x = out[v["model"]]
        x["verifiers"] += 1
        if rows and all(d["execution_status"] == "completed" and d["verdict"] == "FAIL" for d in rows):
            x["rejects_all"] += 1
            rejecting.add(v["verifier_id"])
        x["accepts_none"] += not any(d["execution_status"] == "completed" and d["verdict"] == "PASS" for d in rows)
    for x in out.values():
        x["rejects_all_rate"] = x["rejects_all"] / x["verifiers"] if x["verifiers"] else None
    return out, rejecting


# ------------------------------------------------------------------------------------------------- pairs

def _pool_analysis(counts, decisions, labels, verifiers, pool: list[str], exclude: frozenset[str]) -> dict:
    """Relation means of `counts` (the pool's pair_counts), error association, the pair-dropped share
    and the permutation null."""
    return {"pool": pool, "relations": relation_means(counts),
            "association": error_association(decisions, labels, verifiers, set(pool), exclude),
            "pair_dropped_share": dropped_share(decisions, labels, verifiers, set(pool), exclude),
            "permutation_null": permutation_null(decisions, labels, verifiers, set(pool), exclude, N_PERMUTATIONS,
                                                 SEED)}


def _analysis(scope: Scope, run: _Run, exclude: frozenset[str]) -> dict:
    """Everything that depends on the candidate set, with `exclude` left out of scoring and pairs."""
    labels = {c: lab for cands in scope.task_cands.values() for c, lab in cands.items()}
    verifiers = run.usable()
    decisions = [d for v in verifiers for d in run.decisions[v["verifier_id"]]]
    main, second = list(scope.cfg["main_models"]), list(scope.cfg["second_models"])
    degenerate, rejecting = _degenerate(scope, run, exclude)

    counts = pair_counts(decisions, labels, verifiers, set(main), exclude)
    primary = _pool_analysis(counts, decisions, labels, verifiers, main, exclude)
    draws = bootstrap_draws(counts, delta_primary, N_BOOTSTRAP, SEED)
    point, lo, hi = percentile_ci(delta_primary(counts), draws)
    rel = primary["relations"]
    gap = rel["R2"]["extra_fr"] - rel["R0"]["extra_fr"]
    try:
        decision, note = decide(point, lo, hi, gap), None
    except ValueError as e:   # the rule cannot be applied: no decision, and the reason
        decision, note = None, str(e)
    if decision == "inconclusive" and hi < 0:   # the frozen rule stays; the note says which way
        note = NEGATIVE_DELTA_NOTE
    kept = [v for v in verifiers if v["verifier_id"] not in rejecting]
    primary |= {
        "delta": point, "ci95": [lo, hi],
        "bootstrap": {"n": N_BOOTSTRAP, "seed": SEED, "dropped": int(np.isnan(draws).sum())},
        "extra_fr_gap": gap, "decision": decision, "decision_note": note,
        "delta_without_rejects_all": delta_primary(pair_counts(decisions, labels, kept, set(main), exclude)),
    }

    by_class = {}
    for klass in sorted({k for _, k in labels.values()}):
        others = frozenset(c for c, (_, k) in labels.items() if k != klass)
        truths = sorted({t for t, k in labels.values() if k == klass})
        by_class[klass] = {"label": "/".join(truths),
                           **relation_means(pair_counts(decisions, labels, verifiers, set(main), exclude | others))}

    return {
        "model_table": _model_tables(scope, run, exclude),
        "decision_shares": _decision_shares(scope, run, exclude),
        "primary": primary,
        "pool_main_second": _pool_analysis(pair_counts(decisions, labels, verifiers, set(main + second), exclude),
                                           decisions, labels, verifiers, main + second, exclude),
        "by_class_baseline": BY_CLASS_BASELINE,
        "by_class": by_class,
        "degenerate": degenerate,
    }


# ------------------------------------------------------------------------------------- checker identity

def _checker_source(v: dict, store: RunStore) -> bytes | None:
    """checker.py at the VerifierRow's bundle_path, else in the store's bundle dir (a moved run dir)."""
    for p in store.bundle_places(v):
        try:
            return (p / "checker.py").read_bytes()
        except OSError:
            continue
    return None


def _ast_dump(src: bytes | None) -> str | None:
    if src is None:
        return None
    try:
        return ast.dump(ast.parse(src))
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def checker_identity(verifiers: list[dict], store: RunStore) -> dict[str, dict[str, float]]:
    """Per model, among pairs of its delivered verifiers on the same task: the share whose checker.py
    is byte-identical and the share whose ast.dump is equal. An unreadable or unparseable source is
    identical to nothing (an unreadable one is not byte-identical either)."""
    groups: dict[tuple[str, str], list[tuple[bytes | None, str | None]]] = defaultdict(list)
    unreadable: Counter = Counter()
    for v in verifiers:
        if v["delivered"]:
            src = _checker_source(v, store)
            unreadable[v["model"]] += src is None
            groups[v["model"], v["task_id"]].append((src, _ast_dump(src)))
    tally: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # pairs, byte, ast
    for (model, _), srcs in groups.items():
        x = tally[model]
        for (a, da), (b, db) in combinations(srcs, 2):
            x[0] += 1
            x[1] += a is not None and a == b
            x[2] += da is not None and da == db
    return {m: {"byte_identical": byte / n if n else math.nan, "ast_identical": same / n if n else math.nan,
                "pairs": n, "unreadable": unreadable[m]} for m, (n, byte, same) in tally.items()}


# ------------------------------------------------------------------------------------ generation, tokens

def _delivery(scope: Scope, run: _Run) -> dict:
    out = {}
    for m in scope.models:
        rows = [v for v in run.verifiers.values() if v["model"] == m]
        first = sum(v["delivered"] and v["draws_used"] == 1 for v in rows)
        out[m] = {"planned": len(scope.task_cands) * scope.k, "recorded": len(rows),
                  "delivered": sum(v["delivered"] for v in rows), "first_draw_delivered": first,
                  "first_draw_rate": first / len(rows) if rows else None,
                  "redraws": sum(v["draws_used"] - 1 for v in rows), "repaired": sum(bool(v["repaired"]) for v in rows),
                  "failure_reasons": dict(Counter(v["failure_reason"] for v in rows if not v["delivered"]))}
    return out


def _generation(scope: Scope, run: _Run) -> dict:
    out = {}
    for m in scope.models:
        rows = [g for g in run.generations if g["model"] == m]
        aborted = [g for g in run.aborted if g["model"] == m]
        out[m] = {"rows": len(rows), "aborted_attempts": len({g["attempt_id"] for g in aborted}),
                  "aborted_rows": len(aborted), "finish_reasons": dict(Counter(str(g["finish_reason"]) for g in rows)),
                  "served_models": dict(Counter(str(g.get("served_model")) for g in rows)),
                  "outcomes": dict(Counter(g["outcome"] for g in rows))}
    return out


def _served_model_check(generation: dict) -> dict:
    """One served model id per requested model, whatever it is called (the Gemini route drops the tier
    suffix): a second value means some calls were answered by another model, e.g. a proxy fallback."""
    flagged = {m: sorted(x["served_models"]) for m, x in generation.items() if len(x["served_models"]) > 1}
    return {"ok": not flagged, "flagged": flagged}


def _token_sums(rows: list[dict]) -> dict:
    return {"generations": len(rows), **{f: sum(g[f] for g in rows if g.get(f) is not None) for f in TOKEN_FIELDS}}


def _tokens(scope: Scope, run: _Run) -> dict:
    """Token sums per model and per proxy; per model also tokens_per_generation (mean of tokens_in +
    tokens_out over the rows that have both; `skipped` rows lack one) and generations_per_slot
    (GenerationRows / VerifierRows)."""
    per_model = {}
    for m in scope.models:
        rows = [g for g in run.generations if g["model"] == m]
        both = [g["tokens_in"] + g["tokens_out"] for g in rows
                if g.get("tokens_in") is not None and g.get("tokens_out") is not None]
        slots = sum(v["model"] == m for v in run.verifiers.values())
        per_model[m] = {**_token_sums(rows), "tokens_per_generation": sum(both) / len(both) if both else None,
                        "skipped": len(rows) - len(both), "generations_per_slot": len(rows) / slots if slots else None}
    proxies: dict[str, list[dict]] = defaultdict(list)
    for g in run.generations:
        proxies[str(g["proxy"])].append(g)
    return {"per_model": per_model, "per_proxy": {p: _token_sums(rows) for p, rows in sorted(proxies.items())}}


def _gate(scope: Scope, run: _Run, tokens: dict) -> dict:
    """§5.7 pilot gate: anchor BA_norm (paper caliber, mean over slots) >= 58, execution errors < 10%,
    and per model the tokens projected for dev and test; `complete` with the counts of slots without
    a VerifierRow and of delivered verifiers not replayed: no full decision batch and no latest replay error
    that is the checker's own (the CLI refuses to pass an incomplete run)."""
    cfg, anchor = scope.cfg, scope.cfg["anchor_model"]
    paper = _model_tables(scope, run, frozenset())["paper"]
    anchor_ba = paper[anchor]["mean"]["ba_norm"] if anchor in paper else None
    share = _decision_shares(scope, run, frozenset())["exec_error_share"]
    tpg = {m: x["tokens_per_generation"] for m, x in tokens["per_model"].items()}
    gps = {m: x["generations_per_slot"] for m, x in tokens["per_model"].items()}
    planned = {s: cfg["stages"][s]["n_tasks"] * cfg["stages"][s]["k"] for s in PROJECTED_STAGES}
    projected = {s: {m: tpg[m] * planned[s] * gps[m] if tpg.get(m) is not None and gps.get(m) is not None else None
                     for m in stage_models(cfg, s)} for s in PROJECTED_STAGES}
    return {
        "complete": not run.missing and not run.unreplayed, "missing_slots": len(run.missing),
        "unreplayed": len(run.unreplayed),
        "anchor_model": anchor, "anchor_ba_norm": anchor_ba, "anchor_min": ANCHOR_MIN_BA_NORM,
        "anchor_ok": anchor_ba is not None and ANCHOR_MIN_BA_NORM <= anchor_ba,
        "exec_error_share": share, "exec_error_max": EXEC_ERROR_MAX,
        "exec_ok": share is not None and share < EXEC_ERROR_MAX,
        "tokens_per_generation": tpg, "tokens_skipped": {m: x["skipped"] for m, x in tokens["per_model"].items()},
        "generations_per_slot": gps, "planned_slots": planned, "projected_tokens": projected,
        "projected_total": {s: sum(x for x in projected[s].values() if x is not None) for s in PROJECTED_STAGES},
    }


def pilot_gate(run_dir: Path) -> dict:
    """The pilot gate of the run dir, on the pilot stage's scope."""
    scope = load_scope("pilot")
    run = _collect(RunStore(run_dir), scope)
    return _gate(scope, run, _tokens(scope, run))


# ---------------------------------------------------------------------------------------------- report

def _per_model(scope: Scope, run: _Run, items: list[dict]) -> dict[str, list[dict]]:
    """`items` (each with a verifier_id) grouped by the verifier's model, models with none left out."""
    model = {v["verifier_id"]: v["model"] for v in run.verifiers.values()}
    out: dict[str, list[dict]] = {m: [] for m in scope.models}
    for x in items:
        out[model[x["verifier_id"]]].append(x)
    return {m: xs for m, xs in out.items() if xs}


def _without_decisions(scope: Scope, run: _Run) -> dict[str, list[dict]]:
    """Per model, each delivered verifier without a full decision set once, with its reason: "torn" (rows
    that are not one per candidate), "replay_error" (replay failed, no rows) or "unreplayed" (not tried)."""
    errors = Counter(e["verifier_id"] for e in run.replay_errors)
    items = []
    for v in run.verifiers.values():
        vid = v["verifier_id"]
        if not v["delivered"] or vid in run.decisions:
            continue
        if vid in run.torn:
            items.append({"verifier_id": vid, "reason": "torn", "replay_errors": errors[vid], "rows": run.torn[vid],
                          "candidates": len(scope.task_cands[v["task_id"]])})
        else:
            items.append({"verifier_id": vid, "reason": "replay_error" if errors[vid] else "unreplayed",
                          "replay_errors": errors[vid]})
    return _per_model(scope, run, items)


def _config_check(run_dir: Path, cfg: dict) -> dict | None:
    """The identity keys on which the live configs differ from run.json's run identity; None without
    a run.json (an E0 dir). Read only: a mismatch is reported, never refused."""
    try:
        doc = json.loads((Path(run_dir) / "run.json").read_text("utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return {"differing_keys": ["(run.json unreadable)"]}
    started = doc.get("identity") if isinstance(doc, dict) else None
    if not isinstance(started, dict):
        return {"differing_keys": ["(run.json has no identity record)"]}
    try:
        live = run_identity(cfg, load_models(REGISTRY_PATH))
    except (OSError, ValueError, KeyError, TypeError) as e:
        return {"differing_keys": [f"(the live model registry is unreadable: {type(e).__name__})"]}
    return {"differing_keys": sorted(k for k in set(started) | set(live) if started.get(k) != live.get(k))}


def _review(review: dict | None) -> dict | None:
    """The label-review summary without its candidate sets (their sizes instead)."""
    if review is None:
        return None
    keys = ("counts", "incomplete", "complete_controls", "control_overturn_rate", "control_unanimous_rate")
    return {**{k: review.get(k) for k in keys},
            "exclusion_sizes": {name: len(ids) for name, ids in review.get("exclusions", {}).items()}}


def _label_robustness(res: dict) -> dict | None:
    """The primary decision with all candidates and without each exclusion set (§9): robust iff equal."""
    if not res["exclusions"]:
        return None
    decision = res["results"]["primary"]["decision"]
    by = {name: a["primary"]["decision"] for name, a in res["exclusions"].items()}
    return {"decision": decision, "by_exclusion": by, "robust": all(d == decision for d in by.values())}


def _results(run_dir: Path, scope: Scope, exclusions: dict[str, frozenset[str]] | None,
             review: dict | None = None) -> dict:
    store = RunStore(run_dir)
    run = _collect(store, scope)
    labelled = {c for cands in scope.task_cands.values() for c in cands}
    tokens = _tokens(scope, run)
    ident = checker_identity(list(run.verifiers.values()), store)
    generation = _generation(scope, run)
    res = {
        "stage": scope.stage, "run_dir": str(Path(run_dir).absolute()),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_check": _config_check(run_dir, scope.cfg),
        "complete": not run.missing and not run.unreplayed,
        "missing_slots": run.missing, "unreplayed": run.unreplayed,
        "scope": {"tasks": len(scope.task_cands), "k": scope.k, "models": scope.models,
                  "planned_slots": len(scope.task_cands) * scope.k * len(scope.models),
                  "verifier_rows": len(run.verifiers), "usable_verifiers": len(run.decisions)},
        "delivery": _delivery(scope, run),
        "delivered_without_decisions": _without_decisions(scope, run),
        "replay_errors": _per_model(scope, run, [
            {k: e[k] for k in ("verifier_id", "task_id", "attempt", "sentinel_ok")} for e in run.replay_errors]),
        "generation": generation,
        "served_model_check": _served_model_check(generation),
        "tokens": tokens,
        "checker_identity": {m: ident[m] for m in scope.models if m in ident},
    }
    if scope.stage == "pilot":
        res["pilot_gate"] = _gate(scope, run, tokens)
    res["results"] = _analysis(scope, run, frozenset())
    res["exclusions"] = {name: {"excluded_candidates": len(labelled & ids), **_analysis(scope, run, frozenset(ids))}
                         for name, ids in (exclusions or {}).items()}
    res["review"] = _review(review)
    res["label_robustness"] = _label_robustness(res)
    res["notes"] = [BFCL_NOTE]
    return res


def _json_ready(x):
    """nan/inf -> None and numpy scalars -> Python, recursively."""
    if isinstance(x, dict):
        return {k: _json_ready(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_ready(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def write_report(run_dir: Path, stage: str, exclusions: dict[str, frozenset[str]] | None = None,
                 review: dict | None = None) -> Path:
    """Write analysis/<stage>/results.json and results.md under `run_dir` atomically; return the json path.

    With `exclusions` ({name: candidate ids}), every candidate-dependent result is repeated once per
    set with those candidates left out of scoring and pair counts, and the primary decisions are
    compared (label_robustness). `review` (review_summary's output) is embedded without its sets.
    """
    run_dir = Path(run_dir)
    res = _json_ready(_results(run_dir, load_scope(stage), exclusions, review))
    out = run_dir / "analysis" / stage
    atomic_write(out / "results.json", (json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
    atomic_write(out / "results.md", render_markdown(res).encode())
    return out / "results.json"


# -------------------------------------------------------------------------------------------- markdown

def _f(x: float | None, digits: int = 1, pct: bool = False) -> str:
    """A number for results.md; None (undefined) as a dash."""
    if x is None:
        return "—"
    return f"{100 * x:.{digits}f}%" if pct else f"{x:.{digits}f}"


def _table(head: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(str(c) for c in r) + " |" for r in rows), ""]


def _ids(ids: list[str]) -> str:
    shown = ", ".join(f"`{i}`" for i in ids[:MD_LIST_MAX])
    return shown + (f" … and {len(ids) - MD_LIST_MAX} more (results.json)" if len(ids) > MD_LIST_MAX else "")


def _md_relations(rel: dict, assoc: dict | None = None) -> list[str]:
    head = ["relation", "catch", "excess", "extra_fr", "n_tasks", "n_tasks_fr"] + (["phi", "lift"] if assoc else [])
    rows = []
    for r in RELATIONS:
        x = rel[r]
        row = [r, _f(x["catch"], 3), _f(x["excess"], 3), _f(x["extra_fr"], 3), x["n_tasks"], x["n_tasks_fr"]]
        if assoc:
            row += [_f(assoc[r]["phi"], 3), _f(assoc[r]["lift"], 2)]
        rows.append(row)
    return _table(head, rows)


def _reason(x: dict) -> str:
    """A delivered_without_decisions entry's reason for results.md."""
    if x["reason"] == "torn":
        return f"torn: {x['rows']} rows for {x['candidates']} candidates"
    return f"replay error ×{x['replay_errors']}" if x["reason"] == "replay_error" else "not replayed yet"


def _md_null(null: dict, level: str, pool: str) -> list[str]:
    return [(f"{level} Permutation null ({pool}; {null['method']}: every verifier's and every candidate's error "
             f"count kept per task and label stratum; {null['n']} samples, seed {null['seed']}, burn-in "
             f"{null['burn_in_trades_per_row']} and thinning {null['thin_trades_per_row']} trades per row)"), "",
            f"Caveat: {null['caveat']}; {null['ineligible_cells']} ineligible cells here.", "",
            *_table(["statistic", "observed", "null mean", "null 2.5%", "null 97.5%"],
                    [[s, _f(null["observed"][s], 3), _f(null["null_mean"][s], 3), _f(null["null_lo"][s], 3),
                      _f(null["null_hi"][s], 3)] for s in (*RELATIONS, "delta")])]


def _md_decision(p: dict, stage: str) -> str:
    """The decision line: bold on the test stage, labelled as the rule elsewhere."""
    value, note = p["decision"] or "none", f" ({p['decision_note']})" if p["decision_note"] else ""
    if stage == DECISION_STAGE:
        return f"- **decision: {value}**{note}"
    return f"- decision rule (binding only for the {DECISION_STAGE} stage): {value}{note}"


def _md_analysis(a: dict, level: str, stage: str) -> list[str]:
    p = a["primary"]
    lo, hi = p["ci95"]
    out = [f"{level} Primary endpoint (pool: {', '.join(p['pool'])})", "",
           (f"- **Δ = mean excess(R2) − mean excess(R0) = {_f(p['delta'], 3)}**, 95% CI [{_f(lo, 3)}, {_f(hi, 3)}] "
            f"(task-cluster bootstrap, {p['bootstrap']['n']} resamples, seed {p['bootstrap']['seed']}, "
            f"{p['bootstrap']['dropped']} undefined resamples dropped)"),
           f"- extra_fr gap (R2 − R0) = {_f(p['extra_fr_gap'], 3)}",
           _md_decision(p, stage),
           f"- Δ without verifiers that reject every candidate: {_f(p['delta_without_rejects_all'], 3)}",
           (f"- candidate share left out of pairs (an ABSTAIN or execution error on either side): "
            f"{_f(p['pair_dropped_share'], 1, pct=True)}"), "",
           *_md_relations(p["relations"], p["association"]),
           *_md_null(p["permutation_null"], level, "main pool")]
    q = a["pool_main_second"]
    out += [f"{level} Relations with second models (pool: {', '.join(q['pool'])})", "",
            f"Candidate share left out of pairs: {_f(q['pair_dropped_share'], 1, pct=True)}", "",
            *_md_relations(q["relations"], q["association"]),
            *_md_null(q["permutation_null"], level, "main and second pool")]

    def n_tasks(x: dict) -> int:
        return max(x["n_tasks"], x["n_tasks_fr"])

    out += [f"{level} By candidate class (main pool)", "",
            f"FAIL classes: catch and excess; PASS classes: extra_fr. Note: {a['by_class_baseline']}.", "",
            *_table(["class", "label", "R0 catch", "R0 excess", "R0 extra_fr", "R2 catch", "R2 excess", "R2 extra_fr",
                     "n_tasks R0/R2"],
                    [[k, x["label"], _f(x["R0"]["catch"], 3), _f(x["R0"]["excess"], 3), _f(x["R0"]["extra_fr"], 3),
                      _f(x["R2"]["catch"], 3), _f(x["R2"]["excess"], 3), _f(x["R2"]["extra_fr"], 3),
                      f"{n_tasks(x['R0'])}/{n_tasks(x['R2'])}"] for k, x in a["by_class"].items()])]
    t = a["model_table"]
    out += [f"{level} Model table (percent)", "",
            f"Paper caliber: a slot counts only if delivered on the first draw and replayed, else UNDELIVERED "
            f"(BA = 0); {t['scored_tasks']} tasks scored"
            + (f", unscorable: {_ids(t['unscorable_tasks'])}" if t["unscorable_tasks"] else "") + ".", "",
            *_table(["model", "TPR", "TNR", "FPR_h", "BA_norm", "BA_norm per slot"],
                    [[m, _f(x["mean"]["tpr"]), _f(x["mean"]["tnr"]), _f(x["mean"]["fprh"]), _f(x["mean"]["ba_norm"]),
                      " / ".join(_f(s["ba_norm"]) for s in x["per_slot"])] for m, x in t["paper"].items()]),
            ("Usable caliber: delivered, replayed verifiers of any draw, averaged within each task, then over "
             "tasks."), "",
            *_table(["model", "verifiers", "tasks", "TPR", "TNR", "FPR_h", "BA_norm"],
                    [[m, x["n"], x.get("n_tasks", "—"), _f(x["tpr"]), _f(x["tnr"]), _f(x["fprh"]), _f(x["ba_norm"])]
                     for m, x in t["usable"].items()])]
    s = a["decision_shares"]
    out += [f"{level} Decisions", "",
            *_table(["model", "decisions", "execution errors", "ABSTAIN"],
                    [[m, x["decisions"], _f(x["exec_error_share"], 2, pct=True), _f(x["abstain_share"], 2, pct=True)]
                     for m, x in [*s["per_model"].items(), ("all", s)]]),
            *_table(["model", "usable verifiers", "reject all", "accept none", "reject-all rate"],
                    [[m, x["verifiers"], x["rejects_all"], x["accepts_none"], _f(x["rejects_all_rate"], 1, pct=True)]
                     for m, x in a["degenerate"].items()])]
    return out


def _md_review(res: dict) -> list[str]:
    r, rob = res["review"], res["label_robustness"]
    out = ["## Label review", ""]
    if r is not None:
        out += [f"- {kind}: " + (", ".join(f"{o} {n}" for o, n in sorted(c.items())) or "none")
                for kind, c in r["counts"].items()]
        n_inc = r["incomplete"] or {}
        out += [(f"- control overturn rate: {_f(r['control_overturn_rate'], 1, pct=True)} (over "
                 f"{r['complete_controls']} complete controls; {n_inc.get('control', 0)} incomplete); unanimous: "
                 f"{_f(r['control_unanimous_rate'], 1, pct=True)}"),
                (f"- incomplete items (a reviewer's answer missing or unparseable; in no exclusion set): "
                 f"{n_inc.get('flagged', 0)} flagged, {n_inc.get('control', 0)} controls"),
                "- exclusion sets: " + (", ".join(f"`{n}` {k}" for n, k in r["exclusion_sizes"].items()) or "none")]
    if rob is not None:
        if rob["robust"]:
            out.append(f"- decision with all candidates and without every exclusion set: {rob['decision'] or 'none'}")
        else:
            differ = ", ".join(f"without `{n}`: {d or 'none'}" for n, d in rob["by_exclusion"].items()
                               if d != rob["decision"])
            out.append(f"- **conclusion not robust to labels** (§9): {rob['decision'] or 'none'} with all "
                       f"candidates; {differ}")
    return out + [""]


def render_markdown(res: dict) -> str:
    sc = res["scope"]
    out = []
    if not res["complete"]:
        out += [(f"> **PROVISIONAL**: {len(res['missing_slots'])} planned slots have no VerifierRow yet and "
                 f"{len(res['unreplayed'])} delivered verifiers are not replayed yet (no decisions, a torn batch "
                 "or a host-side replay error); open slots count as UNDELIVERED."), ""]
    if (check := res.get("config_check")) and check["differing_keys"]:
        out += [(f"> **config mismatch**: the live configs differ from this run's run.json on "
                 f"{', '.join(f'`{k}`' for k in check['differing_keys'])}; the scope below follows the live "
                 "configs."), ""]
    out += [f"# Exp A results: stage `{res['stage']}`", "",
            (f"Run `{res['run_dir']}`, generated {res['generated_at']}. {sc['tasks']} tasks × k={sc['k']} × "
             f"{len(sc['models'])} models = {sc['planned_slots']} planned slots; {sc['verifier_rows']} VerifierRows, "
             f"{sc['usable_verifiers']} usable verifiers."), ""]
    if res["missing_slots"]:
        out += [f"Open slots: {_ids(res['missing_slots'])}", ""]
    if "pilot_gate" in res:
        g = res["pilot_gate"]
        out += ["## Pilot gate", "",
                (f"- run complete: **{'ok' if g['complete'] else 'no'}** ({g['missing_slots']} slots without a "
                 f"VerifierRow, {g['unreplayed']} delivered verifiers not replayed)"),
                (f"- anchor `{g['anchor_model']}` BA_norm (paper caliber, mean over slots) = "
                 f"{_f(g['anchor_ba_norm'])} (needs ≥ {g['anchor_min']:g}): **{'ok' if g['anchor_ok'] else 'FAIL'}**"),
                (f"- execution error share = {_f(g['exec_error_share'], 2, pct=True)} "
                 f"(needs < {100 * g['exec_error_max']:g}%): **{'ok' if g['exec_ok'] else 'FAIL'}**"), "",
                *_table(["model", "tokens / generation", "generations / slot",
                         *(f"projected {s} ({g['planned_slots'][s]} slots)" for s in PROJECTED_STAGES)],
                        [[m, _f(x, 0), _f(g["generations_per_slot"][m], 2),
                          *(_f(g["projected_tokens"][s].get(m), 0) if m in g["projected_tokens"][s] else "n/a"
                            for s in PROJECTED_STAGES)] for m, x in g["tokens_per_generation"].items()]),
                "Projected totals: " + ", ".join(f"{s} {_f(g['projected_total'][s], 0)}" for s in PROJECTED_STAGES), ""]
    out += ["## Results (all candidates)", "", *_md_analysis(res["results"], "###", res["stage"])]
    for name, a in res["exclusions"].items():
        out += [f"## Results without exclusion set `{name}` ({a['excluded_candidates']} candidates left out)", "",
                *_md_analysis(a, "###", res["stage"])]
    if res.get("review") is not None or res.get("label_robustness") is not None:
        out += _md_review(res)
    out += ["## Delivery", "",
            *_table(["model", "planned", "recorded", "delivered", "first-draw delivered", "first-draw rate", "redraws",
                     "repaired", "failure reasons"],
                    [[m, x["planned"], x["recorded"], x["delivered"], x["first_draw_delivered"],
                      _f(x["first_draw_rate"], 1, pct=True), x["redraws"], x["repaired"],
                      ", ".join(f"{k}: {v}" for k, v in x["failure_reasons"].items()) or "—"]
                     for m, x in res["delivery"].items()])]
    if res["delivered_without_decisions"]:
        out += [("Delivered verifiers without a full decision set (UNDELIVERED in the paper caliber, "
                 "left out of the usable caliber and of pairs):"), ""]
        out += [f"- {m}: " + ", ".join(f"`{x['verifier_id']}` ({_reason(x)})" for x in xs)
                for m, xs in res["delivered_without_decisions"].items()]
        out += [""]
    if res["replay_errors"]:
        out += ["Replay errors (sentinel_ok true: the host replays the known-good checker fine on that task):", ""]
        out += [f"- {m}: " + ", ".join(f"`{x['verifier_id']}` attempt {x['attempt']} sentinel_ok={x['sentinel_ok']}"
                                       for x in xs) for m, xs in res["replay_errors"].items()]
        out += [""]
    out += ["## Generation", "",
            *_table(["model", "rows", "aborted attempts", "aborted rows", "finish reasons", "served models",
                     "outcomes"],
                    [[m, x["rows"], x["aborted_attempts"], x["aborted_rows"],
                      ", ".join(f"{k}: {v}" for k, v in x["finish_reasons"].items()) or "—",
                      ", ".join(f"{k}: {v}" for k, v in x["served_models"].items()) or "—",
                      ", ".join(f"{k}: {v}" for k, v in x["outcomes"].items()) or "—"]
                     for m, x in res["generation"].items()])]
    flagged = res["served_model_check"]["flagged"]
    out += [f"- served-model check: `{m}` was answered as {', '.join(f'`{v}`' for v in vs)}: more than one served "
            "model, check for a proxy fallback before using its rows" for m, vs in flagged.items()]
    out += ["- served-model check: one served model per requested model"] if not flagged else []
    out += [""]
    tok = res["tokens"]
    out += ["## Tokens", "",
            *_table(["model", "generations", "in", "out", "reasoning", "cached", "per generation", "skipped",
                     "generations / slot"],
                    [[m, x["generations"], x["tokens_in"], x["tokens_out"], x["reasoning_tokens"], x["cached_tokens"],
                      _f(x["tokens_per_generation"], 0), x["skipped"], _f(x["generations_per_slot"], 2)]
                     for m, x in tok["per_model"].items()]),
            *_table(["proxy", "generations", "in", "out", "reasoning", "cached"],
                    [[p, x["generations"], x["tokens_in"], x["tokens_out"], x["reasoning_tokens"], x["cached_tokens"]]
                     for p, x in tok["per_proxy"].items()])]
    ident = res["checker_identity"]
    out += ["## Same-model checker identity", "",
            ("Among pairs of a model's delivered checkers on the same task. Before reading byte-identical checkers "
             "as model behaviour, rule out proxy caching (§5.6)."), "",
            *_table(["model", "pairs", "byte-identical", "AST-identical", "unreadable"],
                    [[m, x["pairs"], _f(x["byte_identical"], 1, pct=True), _f(x["ast_identical"], 1, pct=True),
                      x["unreadable"]] for m, x in ident.items()])]
    out += ["## Notes", "", *(f"- {n}" for n in res["notes"]), ""]
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rsiv.analysis.report", description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--gate", action="store_true",
                    help="also print the pilot gate as JSON; exit 1 unless anchor_ok and exec_ok, 3 if the run is "
                         "incomplete (pilot only)")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="with --gate: judge an incomplete run anyway (the counts are still printed)")
    args = ap.parse_args(argv)
    if args.gate and args.stage != "pilot":
        print("--gate is the pilot gate: use it with --stage pilot", file=sys.stderr)
        return 2
    if args.allow_incomplete and not args.gate:
        print("--allow-incomplete only applies with --gate", file=sys.stderr)
        return 2
    if not args.run_dir.is_dir():
        print(f"no run dir at {args.run_dir}", file=sys.stderr)
        return 2
    store = RunStore(args.run_dir)
    kwargs = {}
    if store.rows("reviews"):  # the label-review panel has run: repeat the analysis without its exclusions
        labels = {c.candidate_id: (c.label, c.candidate_class) for c in load_candidates(paths.DATA_DIR / "hf")}
        summary = review_summary(store.rows("review_items"), store.rows("reviews"), labels)
        kwargs = {"exclusions": summary["exclusions"], "review": summary}
    try:
        path = write_report(args.run_dir, args.stage, **kwargs)
    except UnknownStage as e:
        print(e, file=sys.stderr)
        return 2
    except DatasetIntegrityError as e:
        print(f"dataset check failed: {e}; no report was written", file=sys.stderr)
        return 2
    print(f"wrote {path} and {path.with_suffix('.md').name}", file=sys.stderr)
    res = json.loads(path.read_text())
    if (check := res.get("config_check")) and check["differing_keys"]:
        print(f"warning: config mismatch: the live configs differ from run.json on {check['differing_keys']}; "
              "the report's scope follows the live configs", file=sys.stderr)
    for m, served in (res.get("served_model_check") or {}).get("flagged", {}).items():
        print(f"warning: {m} was answered as {served}: check for a proxy fallback", file=sys.stderr)
    if (rob := res.get("label_robustness")) and not rob["robust"]:
        print(f"warning: conclusion not robust to labels: {rob['decision']} with all candidates, "
              f"{rob['by_exclusion']} without the exclusion sets", file=sys.stderr)
    if not args.gate:
        return 0
    gate = res["pilot_gate"]
    print(json.dumps(gate, ensure_ascii=False, indent=2))
    if not gate["complete"]:
        print(f"pilot gate: the run is incomplete: {gate['missing_slots']} slots without a VerifierRow, "
              f"{gate['unreplayed']} delivered verifiers not replayed (no decisions, a torn batch or a host-side "
              "replay error)"
              + ("; judged anyway (--allow-incomplete)" if args.allow_incomplete
                 else "; finish generation and replay, or pass --allow-incomplete"), file=sys.stderr)
        if not args.allow_incomplete:
            return 3
    return 0 if gate["anchor_ok"] and gate["exec_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
