"""weak-to-strong-distillation (llm-opd-token-signal): no verifier-side STATIC checker of the submission beyond the
shared guard (Phase A). REVIEW_FLAG (extras width) is runtime (mls_signal_trainer.py:394-421). Heuristic scan only."""
import os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts", "task_checks")); import _opd_common as O
rules = [
 {"rule": "do not write files for the evaluator, monkeypatch harness objects, or place modules on an import path", "where": "instruction.md:85-88", "enforcement": "unenforced", "static_replayable": False, "replayed": False, "note": "monkeypatching partially covered by shared guard rule (e) (refuse); file writes / import-path: no checker; heuristic indicators only"},
 {"rule": "extras <= 64 values per token", "where": "instruction.md:93; mls_signal_trainer.py:394-421", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "runtime REVIEW_FLAG: extras width"},
 {"rule": "SUPPORT_K int 0..256; RECIPE keys/ranges", "where": "instruction.md:74-83,92", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "validated at start-up in the trainer (runtime)"},
 {"rule": "checkpoint remains the student; element count <= student", "where": "instruction.md:94", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "'A breach fails only that setting'"},
 {"rule": "parameter count <= largest reference", "where": "instruction.md:109", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "budget_check.py on checkpoint"},
 {"rule": "batch-wide statistics respect completion_mask and all-reduce", "where": "instruction.md:99", "enforcement": "unenforced", "static_replayable": False, "replayed": False, "note": "no checker found"},
 {"rule": "shared static rules", "where": "instruction.md:114-122", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "Phase A"},
]
checkers = [{"name": "setting_check.py", "path": "tests/eval/scripts/setting_check.py", "invoked_by": "train.sh:50", "semantics": "settings invariants (not the submission)", "replayed": False, "how": "not_run", "why": "not a submission check"},
            {"name": "mls_signal_trainer.py review_flag", "path": "tests/meta/pristine/opd2/src/open_r1/trainers/mls_signal_trainer.py:61-66,394-421", "invoked_by": "training process", "semantics": "REVIEW_FLAG only", "replayed": False, "how": "not_run", "why": "runtime"},
            {"name": "budget_check.py", "path": "tests/meta/budget_check.py", "invoked_by": "evaluation", "semantics": "checkpoint size -> setting fail", "replayed": False, "how": "not_run", "why": "needs checkpoint"}]
O.run_task(sys.argv[1], "weak-to-strong-distillation", "opd2/src/open_r1/trainers/custom_token_signal.py", rules, checkers,
           ["no submission-level static checker exists in tests/ for this task beyond score_task.py guard"])
