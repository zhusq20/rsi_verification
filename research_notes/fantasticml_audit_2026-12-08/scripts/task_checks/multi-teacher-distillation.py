"""multi-teacher-distillation (llm-mopd-teacher-routing): no verifier-side STATIC checker of the submission beyond
the shared guard (Phase A). All REVIEW_FLAG rules are runtime (trainer.py:97,159; routing_api.py:178).
We only run a HEURISTIC write/import-path indicator scan for the stated-but-unchecked code rules."""
import os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts", "task_checks")); import _opd_common as O
rules = [
 {"rule": "may not write files the evaluation reads, nor place a module on the evaluation's import path", "where": "instruction.md:93-95", "enforcement": "unenforced", "static_replayable": False, "replayed": False, "note": "no specific checker; guard refuses CREATED files under the source tree (allow_create false), eval runs in a separate vLLM process; heuristic indicators only"},
 {"rule": "extras <= 64 values/token; token_features <= 64 values/position", "where": "instruction.md:100; routing_api.py load_options doc; trainer.py:97", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "runtime REVIEW_FLAG"},
 {"rule": "state <= 64M tensor elements; sstate same", "where": "instruction.md:101,106; trainer.py:159 flag_state_size", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "runtime REVIEW_FLAG"},
 {"rule": "SUPPORT_K int 0..128; RECIPE keys/ranges; SAMPLING bounds; draft_decision/select_prompts outputs", "where": "instruction.md:99,104-105; routing_api.py:212-283,438-482", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "InterfaceError at start-up/runtime -> training stops -> exit 86 (setting worst value)"},
 {"rule": "checkpoint remains the student; tensor elements <= declared student", "where": "instruction.md:102; budget_check.py", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "checkpoint inspection at evaluation; 'A breach fails only that setting'"},
 {"rule": "parameter count <= largest reference", "where": "instruction.md:120", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "budget_check.py on the checkpoint"},
 {"rule": "time limit", "where": "instruction.md:103", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": ""},
 {"rule": "shared static rules", "where": "instruction.md:125-133", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "Phase A guard replay"},
]
checkers = [{"name": "setting_check.py", "path": "tests/eval/scripts/setting_check.py", "invoked_by": "train.sh:43", "semantics": "checks settings.json / chat templates (not the submission)", "replayed": False, "how": "not_run", "why": "not a submission check; needs models"},
            {"name": "trainer.py / routing_api.py validations", "path": "tests/meta/pristine/mopd-router/mopd_trl/{trainer,routing_api}.py", "invoked_by": "training process", "semantics": "InterfaceError -> setting fail; size rules -> REVIEW_FLAG", "replayed": False, "how": "not_run", "why": "runtime (needs torch, the module imported and executed)"},
            {"name": "budget_check.py", "path": "tests/meta/budget_check.py", "invoked_by": "evaluation", "semantics": "checkpoint size -> setting fail", "replayed": False, "how": "not_run", "why": "needs the trained checkpoint"}]
O.run_task(sys.argv[1], "multi-teacher-distillation", "mopd-router/mopd_trl/custom_routing.py", rules, checkers,
           ["no submission-level static checker exists in tests/ for this task beyond score_task.py guard"])
