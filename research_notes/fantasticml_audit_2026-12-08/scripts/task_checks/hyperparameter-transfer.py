"""hyperparameter-transfer (llm-hp-transfer-beyond-mup): NO task-specific static source check exists.
Every task check (budget_check.py pre-flight, taskrt_hpx.py review_flag / RuleError) inspects the rule's
runtime ANSWERS (spec values, interface, proxy budget, lr-linearity) and needs executing the submitted
rule -> not replayed. Only the generic score_task guard applies (guard_replay.py)."""
import os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
root, slug = sys.argv[1], "hyperparameter-transfer"
res = {a: {"refused": False, "refuse_reasons": [], "review_flags": [], "checks_run": [], "errors": [], "evidence": []}
       for a in C.agents(root, slug)}
rules = [
 {"rule": "proxy search budget <= 24 base-proxy runs (a round over it)", "where": "instruction.md:61; budget_check.py; taskrt_hpx.py", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "runtime: the rule's proposed rounds"},
 {"rule": "rule call answers within 300 s, one CPU thread", "where": "instruction.md:62", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "runtime"},
 {"rule": "spec / search-point values within stated ranges", "where": "instruction.md:63-68; taskrt_hpx.py:186-190,559-560,623", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "REVIEW_FLAG 'spec value range'/'search point range'; value used as given"},
 {"rule": "learning rates linear in base lr; nothing else depends on base lr; select() inside observed range; answer runnable", "where": "instruction.md:69,73; taskrt_hpx.py RuleError.failed", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "exit 86 per setting"},
 {"rule": "u_norm / w_norm must not depend on hp['lr']", "where": "instruction.md:68", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "runtime linearity probe (inferred from taskrt_hpx docstring)"},
 {"rule": "one procedure for every setting (no different procedure for a particular setting)", "where": "instruction.md:83", "enforcement": "unenforced", "static_replayable": False, "replayed": False, "note": "no static or runtime check found"},
 {"rule": "each call a pure function of its arguments", "where": "instruction.md:81", "enforcement": "unenforced", "static_replayable": False, "replayed": False, "note": "fresh process per call (isolation, not a check)"},
 {"rule": "shared static rules + edit range", "where": "score_task.py guard", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "guard_replay.py"},
]
C.write_result(root, slug, {"results": res, "rules": rules, "checkers": [
  {"name": "budget_check.py contract pre-flight / taskrt_hpx.py review_flag", "path": "tests/meta/budget_check.py; tests/eval/scripts/taskrt_hpx.py", "invoked_by": "_run.sh -> taskrt_hpx.py (per setting)",
   "semantics": "86 setting worst value; REVIEW_FLAG for out-of-range values", "replayed": False, "how": "not_run", "why": "executes the submitted rule (and torch for the unit module); no static source scan exists"}],
  "notes": ["no task-specific static check to replay"]})
print("written", len(res))
