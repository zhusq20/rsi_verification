"""cross-layer-information-reuse (llm-pretrain-reuse-compute-limited): approximate plugin-source scan WITH the
compute guard (level.sh passes --compute-guard; lists were printed by an agent in THIS task's image)."""
import os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts", "task_checks")); import _moe_common as M
rules = [
 {"rule": "compute only as PyTorch ops: no other array libraries, custom kernels, graph replay, torch.compile, extra threads, timing/counting probes, gradient hooks, file access", "where": "instruction.md:95; guard.py COMPUTE_DENY_* (image)", "enforcement": "refuse", "static_replayable": True, "replayed": True, "note": "approximate re-implementation"},
 {"rule": "plugin source review lists", "where": "guard.py:95-112 (image)", "enforcement": "flag_only", "static_replayable": True, "replayed": True, "note": "approximate; not stated in instruction.md"},
 {"rule": "evaluation compute per token <= per-level cap", "where": "instruction.md:83; level.sh:22-26", "enforcement": "penalty", "static_replayable": False, "replayed": False, "note": "refused only above 1.02 x cap; between cap and 1.02x only REVIEW_FLAG"},
 {"rule": "decode_step FLOPs per token <= 130,296,820 at d512", "where": "instruction.md:86; run_routed.py:197-198", "enforcement": "refuse", "static_replayable": False, "replayed": False, "note": "runtime measurement"},
 {"rule": "training FLOPs: vocabulary-sized matmul not a product of the output layer", "where": "flopcount_attr.py:301", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "runtime REVIEW_FLAG"},
 {"rule": "model size / exact parameter accounting; token accounting", "where": "instruction.md:82,84,85", "enforcement": "score0", "static_replayable": False, "replayed": False, "note": "any failure at any width -> whole run no score (instruction.md Notes)"},
 {"rule": "shared static rules", "where": "instruction.md:104-112", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "Phase A"},
]
M.run_task(sys.argv[1], "cross-layer-information-reuse", True, rules)
