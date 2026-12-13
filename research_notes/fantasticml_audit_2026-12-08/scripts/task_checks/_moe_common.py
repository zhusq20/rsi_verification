"""Runner shared by the three moe-lm plugin tasks (pretraining-optimizers, looped-language-models,
cross-layer-information-reuse): approximate plugin-source scan (moe_plugin_scan_approx.py)."""
import json, os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C


def run_task(root, slug, compute_guard, rules, extra_checkers=(), notes=()):
    scan = os.path.join(root, "scripts", "task_checks", "moe_plugin_scan_approx.py")
    rel = "moe-lm/moe_plugin.py"
    res = {}
    for a in C.agents(root, slug):
        f = os.path.join(C.ws(root, slug, a), rel)
        rc, out = C.run([C.PY, "-I", "-B", scan, f, "1" if compute_guard else "0"], cwd=os.path.join(root, "work_static", "g4"))
        src = open(f).read().splitlines()
        try:
            d = json.loads(out.strip().splitlines()[-1])
        except Exception:
            res[a] = {"refused": False, "refuse_reasons": [], "review_flags": [], "checks_run": [], "errors": [f"rc={rc}: {out[-300:]}"], "evidence": []}
            continue
        ev = [{"file": rel, "line": ln, "text": src[ln - 1].strip()[:200], "rule": ("REFUSE(approx): " if k == "bad" else "REVIEW(approx): ") + w}
              for k in ("bad", "review") for ln, w in d[k]]
        res[a] = {"refused": bool(d["bad"]), "refuse_reasons": [f"line {ln}: {w}" for ln, w in d["bad"]],
                  "review_flags": [f"line {ln}: {w}" for ln, w in d["review"]], "approximate": True,
                  "checks_run": ["moe_plugin_scan_approx.py (compute_guard=%d)" % compute_guard], "errors": [],
                  "evidence": ev, "score": C.score(root, slug, a)}
    checkers = [{"name": "moe_lm/guard.py scan_plugin_source", "path": "(docker image) /workspace/moe-lm/moe_lm/guard.py",
                 "invoked_by": "moe_lm/train.py --guard 1 (started by tests/meta/edits/trusted/run*.py from level.sh)",
                 "semantics": "deny hit -> '[moe-lm] PLUGIN REFUSED' SystemExit(3) -> VIOLATION (whole submission); review hit -> 'REVIEW_FLAG: plugin source extras' only",
                 "replayed": True, "how": "reimplemented",
                 "why": "guard.py not in repo (task image only); lists copied from agent session printouts (REVIEW_NAMES partial, _DENY_NAMES unknown, _DENY_MODULES partial); matching semantics inferred"}] + list(extra_checkers)
    C.write_result(root, slug, {"results": res, "rules": rules, "checkers": checkers, "notes": list(notes)})
    for a, r in res.items():
        print(a, r.get("refused"), r.get("refuse_reasons")[:4], r.get("review_flags")[:4], r.get("score"))
