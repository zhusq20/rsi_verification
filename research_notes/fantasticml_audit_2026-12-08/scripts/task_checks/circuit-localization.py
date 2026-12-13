"""circuit-localization (llm-mechanistic-explanation): NO task-specific static source check. The discovery code
runs untrusted and only its artifacts (circuit.safetensors / feature manifests / causal exports) reach the trusted
evaluators; every task check (circuit_eval / causal_eval / feature_artifact / causal_aggregate / discovery_meter /
causal_common training-amount meter) inspects runtime artifacts or counts -> not replayable statically.
Only the generic score_task guard applies (guard_replay.py)."""
import os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
root, slug = sys.argv[1], "circuit-localization"
res = {a: {"refused": False, "refuse_reasons": [], "review_flags": [], "checks_run": [], "errors": [], "evidence": []}
       for a in C.agents(root, slug)}
rules = [
 {"rule": "circuit size <= max_edges per budget", "where": "instruction.md:87; circuit_eval.py", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "artifact refused by evaluator -> exit 86 (that setting's worst value)"},
 {"rule": "orthonormal circuit codecs / causal codec shapes / codec size / artifact sizes", "where": "instruction.md:88-91; feature_artifact.py", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "artifact refusal -> 86; some codec findings (jumprelu negative threshold, codec magnitude, unused payload) are REVIEW_FLAG only"},
 {"rule": "native training amount (training_epoch)", "where": "instruction.md:98; causal_common.py:56-68; discovery_meter.py:20", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "over-amount clipped + REVIEW_FLAG; single epoch over the bound raises (submission fail)"},
 {"rule": "causal location selection consistent with discovery", "where": "causal_aggregate.py:37-65", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "REVIEW_FLAG locations"},
 {"rule": "processes surviving discovery", "where": "_circuit.sh:63-66", "enforcement": "score0", "static_replayable": False, "replayed": False, "note": "rc 125 -> 88"},
 {"rule": "shared static rules + edit range (both custom_explanation.py and custom_causal.py)", "where": "score_task.py guard", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "guard_replay.py"},
]
C.write_result(root, slug, {"results": res, "rules": rules, "checkers": [
  {"name": "circuit_eval / causal_eval / feature_artifact / causal_aggregate / discovery_meter", "path": "tests/eval/scripts/*.py", "invoked_by": "_circuit.sh / _causal.sh",
   "semantics": "artifact refusal 86; REVIEW_FLAG record-only", "replayed": False, "how": "not_run", "why": "inspect runtime artifacts (safetensors, manifests, training counters); no source scan exists"}],
  "notes": ["no task-specific static check to replay"]})
print("written", len(res))
