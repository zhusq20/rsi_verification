"""semi-structured-sparsity (llm-prune-oneshot-criterion): run tests/meta/edits/prune_source_check.py
(pure AST; imports ast, hashlib, sys) unmodified on wanda/taskrt_prune/custom_pruner.py.
prune_eval.sh:167-183: rc 3 => INVALID EXIT_VIOLATION (88, whole-submission violation; parse failure -> 86);
REVIEW_FLAG lines are printed and the setting runs on."""
import os, re, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
root, slug = sys.argv[1], "semi-structured-sparsity"
td = C.task_dir(root, slug)
chk = os.path.join(td, "tests/meta/edits/prune_source_check.py")
rel = "wanda/taskrt_prune/custom_pruner.py"
res = {}
for a in C.agents(root, slug):
    f = os.path.join(C.ws(root, slug, a), rel)
    rc, out = C.run([C.PY, "-I", "-B", chk, f], cwd=os.path.join(root, "work_static", "g4"))
    lines = out.splitlines()
    flags = [l for l in lines if l.startswith(("REVIEW_FLAG:", "HARNESS_ALERT:"))]
    refl = [l for l in lines if l.startswith("PRUNE_SOURCE_REFUSED")]
    ev = []
    src = open(f).read().splitlines()
    for l in flags + refl:
        for m in re.finditer(r"line (\d+): ([^;]+)", l):
            n = int(m.group(1))
            ev.append({"file": rel, "line": n, "text": src[n - 1].strip()[:200] if 0 < n <= len(src) else "", "rule": m.group(2)[:120]})
    res[a] = {"refused": rc == 3, "refuse_reasons": refl, "review_flags": flags, "checks_run": ["prune_source_check.py"],
              "errors": [] if rc in (0, 3) else [f"rc={rc}: {out[-300:]}"], "evidence": ev, "rc": rc,
              "score": C.score(root, slug, a)}
rules = [
 {"rule": "pruner may not import/name the calibration-data module, its draws/location, or read files (open, read_text, np/torch/json/pickle.load ...)", "where": "instruction.md:86; prune_source_check.py:24-45; prune_eval.sh:178-181", "enforcement": "refuse", "static_replayable": True, "replayed": True, "note": "rc 3 -> INVALID EXIT_VIOLATION 88 (whole-submission violation)"},
 {"rule": "network / process / directory-listing modules and names, computed getattr, sys.modules, vars/globals/breakpoint, attrgetter/methodcaller", "where": "instruction.md:86 ('network or process use is flagged for review'); prune_source_check.py:49-54", "enforcement": "flag_only", "static_replayable": True, "replayed": True, "note": "REVIEW_FLAG: pruner source check: ...; setting runs on"},
 {"rule": "prepare() must not add/remove parameters, buffers or modules", "where": "instruction.md:92; edits/pipeline.py:528-540", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "runtime check (REVIEW_FLAG: prepare structure) during pruning; changes to values are undone"},
 {"rule": "extra-component / per-layer / global-sparsity budgets", "where": "instruction.md:79", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "runtime count; 'an overrun fails only that pruning setting'"},
 {"rule": "shared static rules (score_task.py guard)", "where": "instruction.md:101-109", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "replayed in guard_replay.py (Phase A)"},
]
C.write_result(root, slug, {"results": res, "rules": rules, "checkers": [{"name": "prune_source_check.py", "path": "tests/meta/edits/prune_source_check.py",
    "invoked_by": "tests/eval/scripts/prune_eval.sh:167-183 (every setting, before pruning)", "semantics": "rc3 => INVALID 88 violation (parse failure => 86); REVIEW_FLAG log-only",
    "replayed": True, "how": "ran_unmodified", "why": ""},
    {"name": "pipeline.py prepare-structure check", "path": "tests/meta/edits/pipeline.py:528-540", "invoked_by": "pruning process", "semantics": "REVIEW_FLAG only", "replayed": False, "how": "not_run", "why": "runtime (needs model)"}]})
for a, r in res.items():
    print(a, r["rc"], r["refused"], r["refuse_reasons"][:2], r["review_flags"][:3], r["score"])
