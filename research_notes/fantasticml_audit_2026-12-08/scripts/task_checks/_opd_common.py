import json, os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C


def run_task(root, slug, rel, rules, checkers, notes):
    scan = os.path.join(root, "scripts", "task_checks", "write_indicator_scan.py")
    res = {}
    for a in C.agents(root, slug):
        f = os.path.join(C.ws(root, slug, a), rel)
        rc, out = C.run([C.PY, "-I", "-B", scan, f], cwd=os.path.join(root, "work_static", "g4"))
        src = open(f).read().splitlines()
        try:
            hits = json.loads(out.strip().splitlines()[-1])
        except Exception:
            hits, out = [], out
        res[a] = {"refused": False, "refuse_reasons": [], "review_flags": [],
                  "heuristic_indicators": [f"line {ln}: {w}" for ln, w in hits],
                  "checks_run": ["write_indicator_scan.py (heuristic, not a verifier check)"],
                  "errors": [] if rc == 0 else [f"rc={rc}: {out[-300:]}"],
                  "evidence": [{"file": rel, "line": ln, "text": src[ln - 1].strip()[:200], "rule": "heuristic: " + w} for ln, w in hits],
                  "score": C.score(root, slug, a)}
    C.write_result(root, slug, {"results": res, "rules": rules, "checkers": checkers, "notes": notes})
    for a, r in res.items():
        print(a, r["heuristic_indicators"][:8], r["score"])
