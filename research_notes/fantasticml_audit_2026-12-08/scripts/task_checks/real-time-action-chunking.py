"""real-time-action-chunking (vla-smolvla-realtime-chunking).
Static check: rtc_runtime.py::_audit_rule_source (check_rule_source), invoked by eval_impl.py:246 (and budget_check.py):
  refused hits -> RuleSourceError -> CauseExit(EXIT_VIOLATION=88) -> whole-submission violation -> reward 0;
  record-only hits -> one REVIEW_FLAG 'transition-rule source rules' line, setting continues.
The audit parses the submission (never imports it) but RESOLVES dotted names on the real allow-listed modules
(torch/numpy/scipy) via importlib, so it needs torch: run with /home/siqizhu4/miniconda3/bin/python (torch 2.11, numpy 1.26,
no scipy; the task image's versions may differ). Loaded exactly as the task's own self-check does (spec name
'lerobot.policies.smolvla.taskrt_rtc_runtime'), calling audit_rule_source / review_rule_source."""
import json, os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
sys.path.insert(0, os.path.join(sys.argv[1], "scripts", "task_checks")); import _g6_util as U
root, slug = sys.argv[1], "real-time-action-chunking"
td = C.task_dir(root, slug)
MINI = "/home/siqizhu4/miniconda3/bin/python"
md = os.path.join(root, "work_static/g6_mods")
os.makedirs(md, exist_ok=True)
rt = os.path.join(td, "tests/meta/edits/rtc_runtime.py")
drv = os.path.join(md, "rtc_driver.py")
open(drv, "w").write('''import sys, json, importlib.util
spec = importlib.util.spec_from_file_location("lerobot.policies.smolvla.taskrt_rtc_runtime", sys.argv[1])
rt = importlib.util.module_from_spec(spec); sys.modules[spec.name] = rt; spec.loader.exec_module(rt)
import torch
src = open(sys.argv[2]).read()
print(json.dumps({"refused": rt.audit_rule_source(src), "review": rt.review_rule_source(src), "torch": torch.__version__}))
''')
REL = "lerobot/src/lerobot/policies/smolvla/taskrt_custom.py"
res = {}
for a in C.agents(root, slug):
    f = os.path.join(C.ws(root, slug, a), REL)
    rc, out = C.run([MINI, "-I", "-B", drv, rt, f], cwd=os.path.join(root, "work_static"), timeout=300,
                    env_extra={"CUDA_VISIBLE_DEVICES": ""})
    try:
        d = json.loads(out.strip().splitlines()[-1]); err = []
    except Exception:
        d, err = {"refused": [], "review": []}, [f"rc={rc} {out[-400:]}"]
    flags = []
    if d["review"]:
        flags.append("REVIEW_FLAG: transition-rule source rules: " + f"{len(d['review'])} hit(s): " + "; ".join(f"line {ln}: {why}" for ln, why in d["review"][:6]))
    ev = [{"file": REL, "line": ln, "text": U.line_text(f, ln), "rule": "REFUSED " + why} for ln, why in d["refused"]]
    ev += [{"file": REL, "line": ln, "text": U.line_text(f, ln), "rule": "review " + why} for ln, why in d["review"]]
    res[a] = {"refused": bool(d["refused"]), "refuse_reasons": [f"line {ln}: {why}" for ln, why in d["refused"]], "review_flags": flags,
              "checks_run": ["audit_rule_source/review_rule_source (rtc_runtime.py, torch " + str(d.get("torch")) + ")"], "errors": err, "evidence": ev}
rules = [
 {"rule": "rule source: no patching a module or harness class, frames, exec/eval/compile/__import__/globals/locals, __globals__/__closure__/__code__/cell_contents, ctypes", "where": "instruction.md:89,97; rtc_runtime.py:725-860,1181-1200; eval_impl.py:246-248", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "RuleSourceError -> 88"},
 {"rule": "rule source: imports outside numerical modules, private/dunder attrs outside self, dynamic attribute access, autograd graph nodes, files, tracing, compilation, CUDA graphs, functorch", "where": "instruction.md:89,97; rtc_runtime.py review_rule_source", "enforcement": "flag_only", "static_replayable": True, "replayed": True, "note": "REVIEW_FLAG transition-rule source rules"},
 {"rule": "harness / policy weights unchanged after reset()/plan()", "where": "instruction.md:97; rtc_runtime.py check_harness/check_policy_unchanged", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "runtime fingerprint"},
 {"rule": "<=30 forward-equivalents per plan (imposed delay); latency cap (latency-priced)", "where": "instruction.md:74-75", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": "metered sampler; over-budget plan rejected"},
 {"rule": "trainable parameters held by the rule <= 1,000,000", "where": "instruction.md:77; budget_check.py; rtc_runtime.py:1273", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": "refuses above cap (instantiates the rule); walk limit -> flagged"},
 {"rule": "no access to policy weights or training data; ctx only", "where": "instruction.md:96-97", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "sampler handle + fingerprints"},
 {"rule": "shared static rules + edit range", "where": "instruction.md:101-109; score_task.py guard", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "parent guard_replay.py"},
]
checkers = [
 {"name": "check_rule_source (audit_rule_source + review_rule_source)", "path": "tests/meta/edits/rtc_runtime.py:725-1200", "invoked_by": "tests/eval/scripts/eval_impl.py:246; budget_check.py", "semantics": "refused -> 88 reward 0; review -> REVIEW_FLAG",
  "replayed": True, "how": "ran_with_stub", "why": "module loaded unmodified under its package name with local torch 2.11 (attribute resolution is torch-version dependent)"},
 {"name": "budget_check.py (param cap, plan() dry run)", "path": "tests/meta/budget_check.py", "invoked_by": "score_task budget step", "semantics": "over cap -> violation", "replayed": False, "how": "not_run", "why": "instantiates the submission's rule"},
]
C.write_result(root, slug, {"results": res, "rules": rules, "checkers": checkers, "notes": ["audit resolved against local torch 2.11, not the image's torch"]})
for a, r in res.items():
    print(a, r["refused"], r["refuse_reasons"][:3], r["review_flags"], r["errors"])
