"""action-tokenization (vla-minivla-action-tokenization).
Static check: tests/meta/edits/atok_runtime.py::check_tokenizer_source -> audit_tokenizer_source (pure AST).
Invoked by tests/eval/scripts/fit_tokenizer.py:63 via _rule(): a hit writes violation.txt and raises;
run.sh:164 -> invalid EXIT_VIOLATION (88) -> score_task: whole-submission VIOLATION -> reward 0.
Replay: the audit function and its constants are extracted ('keep', like the task's own self-check copy);
atok_runtime's module-level numpy import and the rest are not run. _PKG set to 'taskkit' (the package the eval imports it as)."""
import json, os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
sys.path.insert(0, os.path.join(sys.argv[1], "scripts", "task_checks")); import _g6_util as U
root, slug = sys.argv[1], "action-tokenization"
td = C.task_dir(root, slug)
mod = U.keep_module(os.path.join(td, "tests/meta/edits/atok_runtime.py"),
                    ["PATCH_PROTECTED", "_PATCH_ALLOWED_PREFIX", "_protected", "audit_tokenizer_source"],
                    os.path.join(root, "work_static/g6_mods/atok_audit.py"),
                    extra_imports=["ast"], prelude="from typing import Dict, Optional\n_PKG = 'taskkit'")
drv = os.path.join(root, "work_static/g6_mods/atok_driver.py")
open(drv, "w").write("import sys, json\nsys.path.insert(0, sys.argv[1])\nimport atok_audit as A\n"
                     "print(json.dumps(A.audit_tokenizer_source(open(sys.argv[2]).read())))\n")
res = {}
for a in C.agents(root, slug):
    f = os.path.join(C.ws(root, slug, a), "minivla/taskkit/custom_action_tokenizer.py")
    rc, out = C.run([C.PY, "-I", "-B", drv, os.path.dirname(mod), f], cwd=os.path.join(root, "work_static"))
    try:
        hits = json.loads(out.strip().splitlines()[-1])
        err = []
    except Exception:
        hits, err = [], [f"rc={rc} {out[-300:]}"]
    ev = [{"file": "minivla/taskkit/custom_action_tokenizer.py", "line": ln, "text": U.line_text(f, ln), "rule": why} for ln, why in hits]
    res[a] = {"refused": bool(hits), "refuse_reasons": [f"line {ln}: {why}" for ln, why in hits], "review_flags": [],
              "checks_run": ["audit_tokenizer_source (extracted)"], "errors": err, "evidence": ev}
rules = [
 {"rule": "tokenizer may not patch the fixed harness (prismatic, transformers, torch.nn, torch.optim, atok_runtime, libero_runtime, sys.modules)", "where": "atok_runtime.py:334-465; fit_tokenizer.py:63; run.sh:164", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "violation.txt -> exit 88 -> whole-submission violation"},
 {"rule": "vocab <= MAX_VOCAB_SIZE 16640; code_token_ids distinct/not special", "where": "instruction.md:99; atok_runtime.py:240-300", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "TokenizerContractError at runtime -> fit_failed 86"},
 {"rule": "tokenizer float elements <= TOKENIZER_FLOAT_CAP", "where": "atok_runtime.py:467-540; fit_tokenizer.py:_size", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "needs the fitted object (torch)"},
 {"rule": "fit()+extraction not slower than slowest reference; encode/decode time counts", "where": "instruction.md:101-102", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": ""},
 {"rule": "shared static rules + edit range", "where": "instruction.md:110-118; score_task.py guard", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "parent guard_replay.py"},
]
checkers = [{"name": "check_tokenizer_source / audit_tokenizer_source", "path": "tests/meta/edits/atok_runtime.py:334-465", "invoked_by": "tests/eval/scripts/fit_tokenizer.py:63 (and at unpickling, atok_runtime.py:560)",
             "semantics": "any hit -> violation.txt -> run.sh invalid 88 -> reward 0", "replayed": True, "how": "reimplemented", "why": "function + constants extracted unmodified (keep); module-level numpy import skipped; _PKG='taskkit'"}]
C.write_result(root, slug, {"results": res, "rules": rules, "checkers": checkers, "notes": []})
for a, r in res.items():
    print(a, r["refused"], r["refuse_reasons"][:4], r["errors"])
