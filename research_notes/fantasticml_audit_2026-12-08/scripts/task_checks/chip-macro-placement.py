"""chip-macro-placement (chip-macro-placement-search).
Static check: file size of wiremask-bbo/mlsplace/search_policy.py vs MAX_POLICY_BYTES=65536
(tests/eval/scripts/set_*.sh:136-143: `stat -c %s`; over -> `REVIEW_FLAG: policy size: ...`, never refused).
Re-implemented (byte length of the reconstruction). Note: the header comment of set_a.sh (lines 41-42) still
lists "search_policy.py over its size limit" under exit 88, but the code at 136-143 only flags it.
No other static source scan of the submission exists (harness_server.py's ast.parse is of order expressions)."""
import os, sys
root = sys.argv[1]
sys.path.insert(0, os.path.join(root, "scripts")); sys.path.insert(0, os.path.join(root, "scripts", "task_checks"))
import tc_common as C, _g1 as G
slug = "chip-macro-placement"; task = C.task_name(root, slug); td = C.task_dir(root, slug)
rel = "wiremask-bbo/mlsplace/search_policy.py"; CAP = 65536
res, notes = {}, [f"pristine size: {os.path.getsize(os.path.join(td, 'tests/meta/pristine', rel))} bytes"]
for a in G.all_agents(root, slug):
    ws, note = G.ensure_ws(root, slug, task, a)
    r = G.blank(["generic guard (parent replay)", "policy size (reimplemented stat)"])
    r["score"] = C.score(root, slug, a)
    if ws is None:
        r["errors"].append(note); res[a] = r; continue
    n = os.path.getsize(os.path.join(ws, rel)); r["size_bytes"] = n
    if n > CAP:
        r["review_flags"].append(f"REVIEW_FLAG: policy size: search_policy.py is {n} bytes > {CAP}")
        r["evidence"].append({"file": rel, "line": 0, "text": f"{n} bytes", "rule": "size <= 65,536 bytes (flag-only)"})
    r["guard"] = G.guard_outcome(root, slug, a)
    res[a] = r
rules = [
 {"rule": "Shared static rules + edit only lines 39-53 of search_policy.py; no created/deleted files", "where": "instruction.md; score_task.py guard", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "generic guard (parent replay)"},
 {"rule": "search_policy.py <= 65,536 bytes", "where": "instruction.md:85; eval/scripts/set_*.sh:136-143", "enforcement": "flag_only", "static_replayable": True, "replayed": True, "note": "REVIEW_FLAG only (header comment at set_a.sh:41 says 88: stale)"},
 {"rule": "Per-chip operator-call budget; wall time per chip", "where": "instruction.md:83-84", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": "oracle-enforced (budget) / time stop keeps best HPWL"},
 {"rule": "Fixed harness copy unmodified during the run; no surviving policy-uid process", "where": "set_a.sh:129-133,210-215", "enforcement": "score0", "static_replayable": False, "replayed": False, "note": "runtime 88"},
]
checkers = [{"name": "policy size stat", "path": "tests/eval/scripts/set_*.sh:136-143", "invoked_by": "each setting script", "semantics": "REVIEW_FLAG only", "replayed": True, "how": "reimplemented", "why": "bash stat; trivially re-implemented"}]
C.write_result(root, slug, {"rules": rules, "checkers": checkers, "results": res, "notes": notes})
for a, r in res.items(): print(a, r["score"], r.get("size_bytes"), r["review_flags"], (r.get("guard") or {}).get("guard_refused"))
print(notes)
