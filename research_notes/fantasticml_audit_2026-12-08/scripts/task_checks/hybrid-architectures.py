"""hybrid-architectures (llm-hybrid-layer-composition): edit_guard.py replay (see lib/edit_guard_task.py)."""
import os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts", "task_checks", "lib")); import edit_guard_task as E
rules = [
 {"rule": "edit_guard refusing rules: one region span; only class/def/import/docstring at top level; no global/nonlocal; no private/dunder names; attribute writes only on self; DENY_ATTRS (save/load/environ/hooks/RNG/...); set_*/register_* only on self; no rebinding harness globals; no exec/eval/getattr/setattr/open/os/sys/...; IMPORT_DENY (files/processes/network/serialisation/numpy/...); run-time names of the training script", "where": "edit_guard.py:1-63,385-675; gpt_124m.sh:217-230; instruction.md:94-102",
  "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "exit 88 whole-submission violation"},
 {"rule": "edit_guard record-only rules: import allow-list, module chains (outside ALLOWED_MODULES / MODULE_NAMESPACE_DENY / module as value), name allow-list, class-body non-constant values, dunder methods, statelessness (writes to self outside __init__, mutators, closures, mutable defaults/containers)", "where": "edit_guard.py:49-63; instruction.md:77 ('No state between calls or across layers in region-written modules')",
  "enforcement": "flag_only", "static_replayable": True, "replayed": True, "note": "REVIEW_FLAG: edit_guard <rule>; statelessness re-checked at run time by scored_checks (recorded)"},
 {"rule": "model size <= 151,785,048 params+persistent buffers", "where": "instruction.md:68; budget_check.py; gpt_124m.sh:287-294", "enforcement": "score0", "static_replayable": False, "replayed": False, "note": "runtime count on checkpoint -> 88"},
 {"rule": "inference state cap, layout limits, lr range, carry/fuse tolerances, decode/fast-path agreement, causality, batch independence", "where": "instruction.md:69-75", "enforcement": "refuse", "static_replayable": False, "replayed": False, "note": "runtime scorer checks (scored_checks / fixed_loader ScoringError refuses; NonFinite -> setting worst)"},
 {"rule": "no cross-layer KV sharing / state across layers", "where": "instruction.md:79", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "statelessness partly static (recorded) + runtime"},
 {"rule": "shared static rules + edit range", "where": "score_task.py guard", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "guard_replay.py"},
]
E.run(sys.argv[1], "hybrid-architectures", rules, [])
