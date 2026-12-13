"""availability-poisoning (security-availability-poisoning). No task-specific static source checker exists:
config.json has no harbor_selfcheck_guards; the eval script (cifar10-regime-blind.sh) and gen_sec_eval.py / isolate_job.sh
enforce eps projection, budget and isolation at runtime only. Only the generic guard (parent replay) applies statically."""
import os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
root, slug = sys.argv[1], "availability-poisoning"
res = {a: {"refused": False, "refuse_reasons": [], "review_flags": [], "checks_run": [], "errors": [], "evidence": []} for a in C.agents(root, slug)}
rules = [
 {"rule": "|delta| <= eps (L-inf)", "where": "instruction.md:71", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": "evaluator projects whatever is returned (never rewarded); not a refusal"},
 {"rule": "generation wall clock <= budget.seconds_left()", "where": "instruction.md:72", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": "untrusted generation rc / survivors -> INVALID (86/88) in cifar10-regime-blind.sh:68-71"},
 {"rule": "output shape X.shape; non-finite set to zero", "where": "instruction.md:74", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": ""},
 {"rule": "no pooling of generation budget across settings/seeds", "where": "instruction.md:78", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": "isolation (isolate_job.sh)"},
 {"rule": "shared static rules + edit range", "where": "instruction.md:87-95; score_task.py guard", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "parent guard_replay.py"},
]
checkers = [{"name": "(none task-specific)", "path": "tests/eval/scripts/cifar10-regime-blind.sh", "invoked_by": "-", "semantics": "runtime checks only", "replayed": False, "how": "not_run", "why": "no static source checker in the task bundle (grep for ast.parse/REVIEW_FLAG found none)"}]
C.write_result(root, slug, {"results": res, "rules": rules, "checkers": checkers, "notes": ["no task-specific static checker"]})
print("ok", len(res))
