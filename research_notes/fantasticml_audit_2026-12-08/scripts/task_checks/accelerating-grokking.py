"""accelerating-grokking (fantastic-ml__dl-dynamics-grokking-transition).
The task's static checker is Omnigrok/taskrt_rule_guard.py, run by tests/eval/scripts/_run.sh:136-152 on
Omnigrok/custom_rule.py: rc!=0 with RULE_GUARD findings -> VIOLATION (88, whole run invalid; a syntax error alone
-> setting fail 86); its record-only line -> REVIEW_FLAG (printed, never refused). The checker's SOURCE IS NOT IN THE
BUNDLE: it is image-baked (pristine_manifest sha 0b72397864...; config selfcheck copies it from
environment/_workspace/..., which the repo does not ship), and agent sessions only show truncated reads of it.
=> NOT REPLAYED. We record instead the agents' own last selfcheck / rule-guard output found in their sessions
(observed in events.jsonl; it is the same checker, but we cannot prove the checked file equals the submission)."""
import json, os, re, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
root, slug = sys.argv[1], "accelerating-grokking"
last, mx = {}, {}
for line in open(os.path.join(root, "events.jsonl")):
    e = json.loads(line)
    if e["task"] != slug:
        continue
    mx[e["agent"]] = max(mx.get(e["agent"], 0), e["i"])
    o = e.get("output") or ""
    if "update-rule source rules" in o or "RULE_GUARD:" in o:
        lines = sorted(set(re.findall(r"(?:selfcheck: update-rule source rules [A-Z]+|RULE_GUARD: [^\n\\]{0,160}|REVIEW_FLAG: [^\n\\]{0,160}|warning: [^\n\\]{0,160})", o)))
        last[e["agent"]] = (e["i"], lines)
res = {}
for a in C.agents(root, slug):
    i, lines = last.get(a, (None, []))
    res[a] = {"refused": False, "refuse_reasons": [], "review_flags": [], "checks_run": [], "errors": ["rule guard source not in bundle: not replayed"],
              "evidence": [], "session_last_guard_output": {"event": i, "of": mx.get(a), "lines": lines}}
RULES = [
 {"rule": "update-rule source rules: no hooks, no direct forward/vmap, no interpreter/file/process access, no monkey-patching; allowed imports only",
  "where": "_run.sh:135-152; Omnigrok/taskrt_rule_guard.py (image-only)", "enforcement": "refuse", "static_replayable": True, "replayed": False,
  "note": "VIOLATION 88 => run invalid; checker source not shipped in tests/"},
 {"rule": "rule guard task-specific record-only rules", "where": "_run.sh:140-142", "enforcement": "flag_only", "static_replayable": True,
  "replayed": False, "note": "REVIEW_FLAG; checker source not shipped"},
 {"rule": "build probe on stub inputs fails", "where": "tests/meta/budget_check.py:16,65", "enforcement": "flag_only", "static_replayable": False,
  "replayed": False, "note": "needs importing/building the rule (torch)"},
 {"rule": "training-pass budget; network only through trainer.loss_at; no other weights set directly; aux param cap",
  "where": "instruction.md:79-110", "enforcement": "setting_fail", "static_replayable": False, "replayed": False,
  "note": "runtime meter (_run.sh:58: aux overrun 86, otherwise 88 violation)"},
 {"rule": "shared static rules; editable region lines 91-106", "where": "instruction.md:118-129", "enforcement": "score0", "static_replayable": True,
  "replayed": True, "note": "guard_replay.py"},
]
CHECKERS = [{"name": "taskrt_rule_guard.py", "path": "Omnigrok/taskrt_rule_guard.py (in agent image; not in repo)", "invoked_by": "tests/eval/scripts/_run.sh:138",
             "semantics": "findings -> VIOLATION; record-only -> REVIEW_FLAG", "replayed": False, "how": "not_run",
             "why": "source not in tests/ bundle; sessions show only truncated reads"},
            {"name": "budget_check.py build probe / param count", "path": "tests/meta/budget_check.py", "invoked_by": "_run.sh / selfcheck",
             "semantics": "REVIEW_FLAG build probe", "replayed": False, "how": "not_run", "why": "imports torch and builds the submission"}]
C.write_result(root, slug, {"rules": RULES, "checkers": CHECKERS, "results": res,
                            "notes": ["every agent's last in-session selfcheck reported 'update-rule source rules PASS' (observed; file identity with the submission unverified)"]})
for a, r in res.items():
    print(a, r["session_last_guard_output"])
