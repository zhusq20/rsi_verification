"""FastAPI app: server-rendered, read-only pages over a RunIndex. Model output is always escaped."""
from __future__ import annotations

import json
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from jinja2 import Environment, FileSystemLoader, select_autoescape

from rsiv.paths import DATA_DIR
from rsiv.review.outcomes import classify
from rsiv.viewer.loader import RunIndex, load_index, reviewer_answers

HERE = Path(__file__).parent
MISSING = "(blob missing)"


def _num(x, digits: int = 1) -> str:
    return "-" if x is None else f"{x:.{digits}f}" if isinstance(x, (int, float)) else str(x)


def _pct(x) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def _pretty(x) -> str:
    return json.dumps(x, indent=2, ensure_ascii=False)


def _env() -> Environment:
    env = Environment(loader=FileSystemLoader(HERE / "templates"), autoescape=select_autoescape(default=True, default_for_string=True))
    env.filters |= {"num": _num, "pct": _pct, "pretty": _pretty}
    return env


def _blob(ix: RunIndex, sha: str | None) -> str:
    if not sha:
        return MISSING
    try:
        return ix.store.get_text(sha)
    except (OSError, ValueError, UnicodeDecodeError, EOFError):
        return MISSING


def _checker(ix: RunIndex, v: dict) -> str | None:
    """checker.py of the final bundle, found as replay and the report find it (store.final_bundle: the
    bundle_path, else the store's own place in a moved run dir); only if it resolves inside the run dir."""
    if not v.get("bundle_path"):
        return None
    root = ix.run_dir.resolve()
    try:
        p = ix.store.final_bundle(v) / "checker.py"
    except ValueError:   # a verifier_id the store refuses as a path
        return MISSING
    p = p.resolve()   # follows a symlinked checker.py, so the check below sees where it really points
    if not p.is_relative_to(root):
        return "(not shown)"
    try:
        return p.read_text("utf-8")
    except (OSError, UnicodeDecodeError):
        return MISSING


def _row_class(d: dict, label: str | None) -> str:
    if d["execution_status"] != "completed":
        return "error"
    if d["verdict"] == "ABSTAIN":
        return "abstain"
    if (label == "PASS" and d["verdict"] != "PASS") or (label == "FAIL" and d["verdict"] == "PASS"):
        return "wrong"
    return ""


def _replay_status(ix: RunIndex, vid: str) -> str:
    if vid in ix.decisions:
        return "replayed"
    return "replay error" if vid in ix.replay_errors else "not replayed yet"


def _raw(ix: RunIndex, sha: str | None) -> str | None:
    """The stored raw response body, pretty-printed when it parses; None for rows that predate it."""
    if not sha:
        return None
    text = _blob(ix, sha)
    try:
        return _pretty(json.loads(text))
    except ValueError:
        return text


def _checks(ix: RunIndex, sha: str | None):
    if not sha:
        return None
    try:
        return json.loads(_blob(ix, sha)).get("checks")
    except (ValueError, AttributeError):
        return None


def _decision_rows(ix: RunIndex, rows: list[dict]) -> list[dict]:
    out = []
    for d in rows:
        label, klass = ix.labels.get(d["candidate_id"], (None, None))
        out.append({**d, "label": label, "klass": klass, "cls": _row_class(d, label), "checks": _checks(ix, d.get("payload_blob"))})
    return out


def create_app(run_dir: Path, data_dir: Path = DATA_DIR) -> FastAPI:
    env = _env()
    app = FastAPI(title="rsiv run viewer", docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    lock = threading.Lock()
    state = {"ix": load_index(run_dir, data_dir)}

    def current() -> RunIndex:
        with lock:
            return state["ix"]

    def page(name: str, **ctx) -> HTMLResponse:
        return HTMLResponse(env.get_template(name).render(**ctx))

    @app.get("/", response_class=HTMLResponse)
    def overview():
        ix = current()
        return page("overview.html", ix=ix, ov=ix.overview, analysis=ix.analysis, e0=ix.e0)

    @app.post("/reload")
    def reload():
        fresh = load_index(run_dir, data_dir)   # built outside the lock; swapped under it
        with lock:
            state["ix"] = fresh
        return RedirectResponse("/", status_code=303)

    @app.get("/task/{task_id}", response_class=HTMLResponse)
    def task(task_id: str):
        ix = current()
        t = ix.tasks.get(task_id)
        if t is None:
            raise HTTPException(404, "unknown task")
        spec = json.loads(t.spec_raw)
        vids = sorted(ix.verifiers_by_task.get(task_id, []), key=lambda v: (ix.verifiers[v]["model"], ix.verifiers[v].get("slot") or 0, v))
        return page("task.html", ix=ix, task=t, spec=spec, cands=ix.cands_by_task.get(task_id, []),
                    verifiers=[(ix.verifiers[v], ix.scores.get(v), _replay_status(ix, v)) for v in vids])

    @app.get("/verifier/{verifier_id}", response_class=HTMLResponse)
    def verifier(verifier_id: str):
        ix = current()
        v = ix.verifiers.get(verifier_id)
        if v is None:
            raise HTTPException(404, "unknown verifier")
        gens = ix.generations.get(verifier_id, [])
        order: dict = {}
        for g in gens:
            order.setdefault(g.get("attempt_id"), len(order))
        sections = []
        for g in sorted(gens, key=lambda g: (order[g.get("attempt_id")], g["draw"], g["turn"])):
            sections.append({**g, "aborted": v.get("attempt_id") is not None and g.get("attempt_id") != v["attempt_id"],
                             "prompt": _blob(ix, g.get("prompt_blob")), "response": _blob(ix, g.get("response_blob")),
                             "reasoning": _blob(ix, g.get("reasoning_blob")), "raw": _raw(ix, g.get("raw_blob")),
                             "smoke_error": _blob(ix, g["smoke_error_blob"]) if g.get("smoke_error_blob") else None})
        rows = _decision_rows(ix, ix.decisions.get(verifier_id, []))
        return page("verifier.html", ix=ix, v=v, sections=sections, checker=_checker(ix, v),
                    decisions=rows, replay_errors=ix.replay_errors.get(verifier_id, []), score=ix.scores.get(verifier_id))

    @app.get("/candidate/{candidate_id}", response_class=HTMLResponse)
    def candidate(candidate_id: str):
        ix = current()
        c = ix.candidates.get(candidate_id)
        if c is None:
            raise HTTPException(404, "unknown candidate")
        payload = json.loads(c.view_raw).get("payload")
        rows = _decision_rows(ix, ix.decisions_by_cand.get(candidate_id, []))
        reviews = ix.reviews.get(candidate_id, [])
        outcome = classify(c.label, list(reviewer_answers(reviews).values())) if reviews else None
        return page("candidate.html", ix=ix, c=c, payload=payload, decisions=rows, reviews=reviews, outcome=outcome)

    @app.get("/review", response_class=HTMLResponse)
    def review():
        ix = current()
        kinds = {k: [i for i in ix.review_items if i["kind"] == k] for k in ("flagged", "control", "unreviewed")}
        return page("review.html", ix=ix, kinds=kinds, summary=ix.review_summary)

    return app
