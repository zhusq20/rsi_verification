"""linear-attention (llm-linear-attention): edit_guard.py replay (see lib/edit_guard_task.py)."""
import os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts", "task_checks", "lib")); import edit_guard_task as E
rules = [
 {"rule": "edit_guard refusing rules: one region span; only class/def/import/docstring at top level; no global/nonlocal; no private/dunder names; attribute writes only on self; DENY_ATTRS; names outside allow-list; no shadowing configure_optimizers/get_lr; no rebinding harness globals", "where": "edit_guard.py docstring + check_all; gpt_124m.sh:214-230; instruction.md shared rules",
  "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "exit 88 whole-submission violation; fixed_loader also refuses at scoring"},
 {"rule": "edit_guard record-only: import/module-chain allow-list, fresh-function rules (no writes to self outside __init__, mutators, closures, mutable defaults), the .dtype rule", "where": "edit_guard.py:32-38", "enforcement": "flag_only", "static_replayable": True, "replayed": True, "note": "REVIEW_FLAG: edit_guard <rule>"},
 {"rule": "parameter count window / training recipe / state size / causality", "where": "instruction.md Limits; budget_check.py; scored_checks.py", "enforcement": "refuse", "static_replayable": False, "replayed": False, "note": "runtime"},
 {"rule": "shared static rules + edit range", "where": "score_task.py guard", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "guard_replay.py"},
]
E.run(sys.argv[1], "linear-attention", rules, [])
