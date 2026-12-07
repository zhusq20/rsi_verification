"""Build the in-memory index the viewer renders from: rows, labels and aggregates, read once."""
from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from rsiv.analysis.metrics import TaskScore, score_task
from rsiv.data.candidates import load_candidates
from rsiv.data.vb_dataset import load_tasks
from rsiv.paths import DATA_DIR
from rsiv.review.outcomes import classify, review_summary
from rsiv.store import RunStore


@dataclass
class RunIndex:
    run_dir: Path
    store: RunStore
    run_json: dict = field(default_factory=dict)
    tasks: dict = field(default_factory=dict)            # task_id -> Task
    candidates: dict = field(default_factory=dict)       # candidate_id -> Candidate
    cands_by_task: dict = field(default_factory=dict)    # task_id -> [Candidate]
    labels: dict = field(default_factory=dict)           # candidate_id -> (label, klass)
    verifiers: dict = field(default_factory=dict)        # verifier_id -> VerifierRow (or {} if only generations)
    generations: dict = field(default_factory=dict)      # verifier_id -> [GenerationRow] in file order
    decisions: dict = field(default_factory=dict)        # verifier_id -> [DecisionRow]
    decisions_by_cand: dict = field(default_factory=dict)
    replay_errors: dict = field(default_factory=dict)    # verifier_id -> [row]
    verifiers_by_task: dict = field(default_factory=dict)
    scores: dict = field(default_factory=dict)           # verifier_id -> TaskScore (complete decision sets only)
    review_items: list = field(default_factory=list)
    reviews: dict = field(default_factory=dict)          # candidate_id -> [ReviewRow]
    outcomes: dict = field(default_factory=dict)         # candidate_id -> classify() outcome
    review_summary: dict | None = None
    review_error: str | None = None
    overview: dict = field(default_factory=dict)
    analysis: list = field(default_factory=list)
    e0: dict | None = None


def _read_json(path: Path) -> dict | None:
    try:
        doc = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _load_dataset(data_dir: Path) -> tuple[list, list]:
    hf = Path(data_dir) / "hf"
    try:
        return load_tasks(hf), load_candidates(hf)
    except (OSError, ValueError, KeyError):
        return [], []


def _answers(reviews: list[dict]) -> list[bool | None]:
    final: dict[str, bool | None] = {}
    for r in reviews:  # the later row of a reviewer wins
        final[r["reviewer"]] = r["permitted"] if r.get("parse_error") is None else None
    return list(final.values())


def _model_overview(ix: RunIndex) -> dict:
    models: dict[str, dict] = {}

    def m(name):
        return models.setdefault(name, {
            "delivered": 0, "undelivered": 0, "replayed": 0, "not_replayed": 0, "first_draw": 0, "redraws": 0,
            "failures": Counter(), "decisions": 0, "errors": 0, "abstains": 0, "tokens_in": 0, "tokens_out": 0,
            "reasoning_tokens": 0, "scored": 0, "_tpr": [], "_tnr": []})

    proxies: dict[str, dict] = defaultdict(lambda: {"tokens_in": 0, "tokens_out": 0, "reasoning_tokens": 0, "calls": 0})
    for vid, v in ix.verifiers.items():
        x = m(v["model"])
        x["delivered" if v.get("delivered") else "undelivered"] += 1
        x["replayed" if vid in ix.decisions or vid in ix.replay_errors else "not_replayed"] += 1
        if v.get("delivered") and v.get("draws_used") == 1:
            x["first_draw"] += 1
        x["redraws"] += max(0, (v.get("draws_used") or 1) - 1)
        if v.get("failure_reason"):
            x["failures"][v["failure_reason"]] += 1
        for d in ix.decisions.get(vid, []):
            x["decisions"] += 1
            x["errors"] += d["execution_status"] != "completed"
            x["abstains"] += d["verdict"] == "ABSTAIN"
        if vid in ix.scores:
            s = ix.scores[vid]
            x["scored"] += 1
            x["_tpr"].append(s.tpr)
            x["_tnr"].append(s.tnr)
    for gens in ix.generations.values():
        for g in gens:
            for key in ("tokens_in", "tokens_out", "reasoning_tokens"):
                val = g.get(key) or 0
                m(g["model"])[key] += val
                proxies[str(g.get("proxy"))][key] += val
            proxies[str(g.get("proxy"))]["calls"] += 1
    for x in models.values():
        x["failures"] = dict(x["failures"])
        x["error_share"] = x["errors"] / x["decisions"] if x["decisions"] else None
        x["abstain_share"] = x["abstains"] / x["decisions"] if x["decisions"] else None
        tpr, tnr = x.pop("_tpr"), x.pop("_tnr")
        if tpr:
            a, b = statistics.mean(tpr), statistics.mean(tnr)
            x.update(tpr=100 * a, tnr=100 * b, ba_norm=100 * (a + b) - 100)
        else:
            x.update(tpr=None, tnr=None, ba_norm=None)
    failures = Counter()
    for x in models.values():
        failures.update(x["failures"])
    return {"models": dict(sorted(models.items())), "proxies": dict(sorted(proxies.items())),
            "failures": dict(failures), "n_verifiers": len(ix.verifiers), "n_decisions": sum(map(len, ix.decisions.values()))}


def _load_analysis(run_dir: Path) -> list[dict]:
    decisions = run_dir / "decisions.jsonl"
    dec_mtime = decisions.stat().st_mtime if decisions.exists() else None
    out = []
    for p in sorted((run_dir / "analysis").glob("*/results.json")):
        doc = _read_json(p)
        entry = {"stage": p.parent.name, "ok": doc is not None, "stale": False}
        if doc is not None:
            primary = (doc.get("results") or {}).get("primary") or {}
            entry |= {
                "complete": doc.get("complete"), "missing_slots": doc.get("missing_slots") or [],
                "delta": primary.get("delta"), "ci95": primary.get("ci95"),
                "decision": primary.get("decision"), "decision_note": primary.get("decision_note"),
                "paper": ((doc.get("results") or {}).get("model_table") or {}).get("paper") or {},
                "generated_at": doc.get("generated_at"),
            }
            entry["stale"] = dec_mtime is not None and p.stat().st_mtime < dec_mtime
        out.append(entry)
    return out


def load_index(run_dir: Path, data_dir: Path = DATA_DIR) -> RunIndex:
    run_dir = Path(run_dir)
    store = RunStore(run_dir)
    ix = RunIndex(run_dir=run_dir, store=store, run_json=_read_json(run_dir / "run.json") or {})
    tasks, cands = _load_dataset(data_dir)
    ix.tasks = {t.task_id: t for t in tasks}
    ix.candidates = {c.candidate_id: c for c in cands}
    ix.labels = {c.candidate_id: (c.label, c.candidate_class) for c in cands}
    by_task: dict[str, list] = defaultdict(list)
    for c in cands:
        by_task[c.task_id].append(c)
    ix.cands_by_task = dict(by_task)

    for g in store.rows("generations"):
        ix.generations.setdefault(g["verifier_id"], []).append(g)
    for v in store.rows("verifiers"):
        ix.verifiers[v["verifier_id"]] = v   # the later row of a verifier wins
    for vid, gens in ix.generations.items():   # generations of a run still in flight have no VerifierRow yet
        if vid not in ix.verifiers:
            g = gens[0]
            ix.verifiers[vid] = {"verifier_id": vid, "model": g["model"], "family": g.get("family"),
                                 "task_id": g["task_id"], "split": g.get("split"), "slot": g.get("slot"),
                                 "delivered": False, "failure_reason": "(in progress)", "draws_used": None,
                                 "repaired": None, "bundle_path": None, "checker_sha": None, "attempt_id": None,
                                 "in_progress": True}
    for d in store.rows("decisions"):
        ix.decisions.setdefault(d["verifier_id"], []).append(d)
        ix.decisions_by_cand.setdefault(d["candidate_id"], []).append(d)
    for e in store.rows("replay_errors"):
        ix.replay_errors.setdefault(e["verifier_id"], []).append(e)
    for vid, v in ix.verifiers.items():
        ix.verifiers_by_task.setdefault(v["task_id"], []).append(vid)

    for vid, rows in ix.decisions.items():
        labels = {c.candidate_id: ix.labels[c.candidate_id] for c in ix.cands_by_task.get(ix.verifiers.get(vid, {}).get("task_id"), [])}
        try:
            ix.scores[vid] = score_task(rows, labels)
        except (ValueError, KeyError):
            pass   # incomplete or degenerate: not scored

    ix.review_items = store.rows("review_items")
    for r in store.rows("reviews"):
        ix.reviews.setdefault(r["candidate_id"], []).append(r)
    for i in ix.review_items:
        cid = i["candidate_id"]
        if i["kind"] != "unreviewed" and cid in ix.labels:
            ix.outcomes[cid] = classify(ix.labels[cid][0], _answers(ix.reviews.get(cid, [])))
    if ix.review_items:
        try:
            ix.review_summary = review_summary(ix.review_items, store.rows("reviews"), ix.labels)
        except (KeyError, ValueError) as e:
            ix.review_error = f"summary unavailable: {e!r}"

    ix.overview = _model_overview(ix)
    ix.analysis = _load_analysis(run_dir)
    ix.e0 = _read_json(run_dir / "analysis" / "e0" / "e0_report.json")
    return ix
