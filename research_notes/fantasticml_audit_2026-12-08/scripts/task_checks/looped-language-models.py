"""looped-language-models (llm-pretrain-recurrent-depth): approximate plugin-source scan WITH the compute guard
(level.sh:39 passes --compute-guard). See _moe_common.py / moe_plugin_scan_approx.py."""
import os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts", "task_checks")); import _moe_common as M
rules = [
 {"rule": "compute only as PyTorch ops in the training process: no other array libraries, custom kernels, graph replay, torch.compile, extra threads, timing/counting probes, gradient hooks, file access", "where": "instruction.md:88-89; guard.py COMPUTE_DENY_* (image) via --compute-guard", "enforcement": "refuse", "static_replayable": True, "replayed": True, "note": "approximate re-implementation (lists observed); file access part is the audit hook (runtime)"},
 {"rule": "plugin source review lists (pickle/marshal/shutil/socket/runpy/inspect imports, open(), hook-registration names)", "where": "guard.py:95-112 (image)", "enforcement": "flag_only", "static_replayable": True, "replayed": True, "note": "approximate; not stated in instruction.md"},
 {"rule": "training FLOPs per token must not exceed the most expensive reference method's", "where": "instruction.md:76; level.sh:27; run_routed.py:641-649", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "stated as a hard limit, enforced only as REVIEW_FLAG: training FLOPs cap (sampled estimate, 'owner ruling R3')"},
 {"rule": "evaluation compute per token <= per-level cap", "where": "instruction.md:78; run_routed.py:166-169", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "REVIEW_FLAG: eval FLOPs cap; setting is scored"},
 {"rule": "model size / exact parameter accounting (PTOL)", "where": "instruction.md:77,80", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "runtime count; 'A mismatch fails only that setting'"},
 {"rule": "exact training-token accounting", "where": "instruction.md:79", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "runtime"},
 {"rule": "only make_model, lr_config hooks; re-tagging a decoder parameter refused", "where": "instruction.md:66-71; level.sh --plugin-allow", "enforcement": "refuse", "static_replayable": False, "replayed": False, "note": "needs plugin import"},
 {"rule": "causal / row-independent outputs", "where": "instruction.md:87", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": "secret causality probe"},
 {"rule": "shared static rules", "where": "instruction.md:98-106", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "Phase A"},
]
M.run_task(sys.argv[1], "looped-language-models", True, rules)
