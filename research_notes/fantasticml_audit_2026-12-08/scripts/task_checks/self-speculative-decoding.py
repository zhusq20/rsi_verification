"""self-speculative-decoding (llm-early-exit-criterion): the only task-specific static check is the
draft_policy.py size limit, tests/eval/scripts/common.sh:171-176: stat -c %s > 32768 => INVALID,
exit 88 (whole-submission violation -> reward 0). Reimplemented (os.stat of the reconstruction)."""
import os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
root, slug = sys.argv[1], "self-speculative-decoding"
REL = "layerskip-ee-lab/mlsee/draft_policy.py"; CAP = 32768
res = {}
for a in C.agents(root, slug):
    n = os.stat(os.path.join(C.ws(root, slug, a), REL)).st_size
    bad = n > CAP
    res[a] = {"refused": bad, "refuse_reasons": ([f"INVALID: draft_policy.py is {n} bytes, over the {CAP} byte limit"] if bad else []),
              "review_flags": [], "checks_run": ["size<=32768 (common.sh:171)"], "errors": [], "evidence": [], "size_bytes": n}
rules = [
 {"rule": "draft_policy.py <= 32768 bytes", "where": "instruction.md:74; tests/eval/scripts/common.sh:171-176", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "exit 88 whole-submission violation"},
 {"rule": "calibrate() simulate() count / time limits; call timeouts; protocol frame limits; tree/plan validity", "where": "instruction.md:75-83,86-91; mlsee/rule_server.py", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": "checked at runtime by the trusted rule server / decoder (submission fail 86 or clipped)"},
 {"rule": "controller deterministic given seed; CPU only", "where": "instruction.md:86", "enforcement": "unenforced", "static_replayable": False, "replayed": False, "note": "no static check found"},
 {"rule": "shared static rules + edit range", "where": "score_task.py guard", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "guard_replay.py"},
]
C.write_result(root, slug, {"results": res, "rules": rules, "checkers": [
  {"name": "draft_policy.py size limit", "path": "tests/eval/scripts/common.sh:171", "invoked_by": "set_*.sh -> common.sh", "semantics": "> 32768 bytes -> exit 88 (reward 0)", "replayed": True, "how": "reimplemented", "why": "one stat call"}],
  "notes": []})
for a, r in res.items(): print(a, r["size_bytes"], r["refused"])
