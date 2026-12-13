"""humanoid-motion-tracking (robo-humanoid-motion-tracking).
Static check in the eval path: tests/eval/scripts/prepare_submission.py (track.sh:121-130), stdlib-only:
  * size rule (submission_rules.py): data bytes in algo/+engines/ > 350,000 or source > 32 MiB or no algo/train.py ->
    exit 3 -> fail_submission -> NaN line + EXIT_SUB (86) -> that setting gets its worst value (every setting runs the
    same check, so all settings fail);
  * data_flags(algo/): REVIEW_FLAG 'submission data' lines (encoded-looking literals, big numeric literals, decoding
    modules, non-source files >=16 KiB) -- record only.
prepare_submission.py DELETES non-submission entries of --package, so it is run unmodified on a scratch COPY of the
reconstructed workspace. Caveat: provided engine files the agent did not change are not in code.json, so the
engines/ part is a lower bound (the bundle states provided engines carry < 2 KB of counted data); binary files are
not published on the website."""
import os, re, shutil, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
sys.path.insert(0, os.path.join(sys.argv[1], "scripts", "task_checks")); import _g6_util as U
root, slug = sys.argv[1], "humanoid-motion-tracking"
td = C.task_dir(root, slug)
prep = os.path.join(td, "tests/eval/scripts/prepare_submission.py")
scratch = os.path.join(root, "work_static/g6_tmp/hmt")
res = {}
for a in C.agents(root, slug):
    dst = os.path.join(scratch, a)
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(C.ws(root, slug, a), dst)
    pkg = os.path.join(dst, "supermimic")
    os.makedirs(os.path.join(pkg, "engines"), exist_ok=True)
    own = os.path.join(dst, "own.txt")
    rc, out = C.run([C.PY, "-I", "-B", prep, "--package", pkg, "--limit", "350000", "--own-out", own],
                    cwd=os.path.join(root, "work_static"), timeout=600)
    flags = [l for l in out.splitlines() if l.startswith(("REVIEW_FLAG:", "HARNESS_ALERT:"))]
    sub = [l for l in out.splitlines() if l.startswith("SUBMISSION ")]
    refused = rc == 3
    reasons = [l for l in out.splitlines() if not l.startswith(("REVIEW_FLAG:", "SUBMISSION ", "HARNESS_ALERT:"))] if refused else []
    ev = []
    for fl in flags:
        m = re.search(r"submission data: ([^:]+):(\d+): (.*)", fl)
        if m:
            ln = int(m.group(2)); fp = os.path.join(C.ws(root, slug, a), "supermimic", m.group(1))
            ev.append({"file": "supermimic/" + m.group(1), "line": ln, "text": U.line_text(fp, ln)[:160], "rule": "submission data: " + m.group(3)})
        else:
            m = re.search(r"submission data: ([^:]+): (.*)", fl)
            if m:
                ev.append({"file": "supermimic/" + m.group(1), "line": 0, "text": "", "rule": "submission data: " + m.group(2)})
    res[a] = {"refused": refused, "refuse_reasons": reasons, "review_flags": flags, "checks_run": ["prepare_submission.py (on a copy)"],
              "errors": [] if rc in (0, 3) else [f"rc={rc}: {out[-300:]}"], "evidence": ev, "submission_line": sub,
              "n_files_published": len(C.changed_files(root, slug, a))}
    shutil.rmtree(dst, ignore_errors=True)
rules = [
 {"rule": "submission holds <= 350,000 bytes of data (non-source files, number tables, encoded runs) in algo/+engines/; source <= 32 MiB; algo/train.py exists", "where": "instruction.md:61,69; submission_rules.py; prepare_submission.py:190-205; track.sh:121-127", "enforcement": "setting_fail", "static_replayable": True, "replayed": True, "note": "exit 3 -> fail_submission -> 86 (worst value per setting; all settings run the same check)"},
 {"rule": "training from scratch: no carried-in trained parameters/data (encoded literals, big numeric literals, decoding modules, large non-source files in algo/)", "where": "instruction.md:61; prepare_submission.py:15-18,54-103", "enforcement": "flag_only", "static_replayable": True, "replayed": True, "note": "REVIEW_FLAG submission data"},
 {"rule": "deployed policy <= 9,118,195 floats; archive <= 9,118,200 values", "where": "instruction.md:71; selfcheck_archive.py / eval_tracking.py", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": "needs the exported archive (torch)"},
 {"rule": "engine build: no motion data, no network, <=900 s wall / 180 s GPU", "where": "instruction.md:70; track.sh:195-215", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": "build dropped + REVIEW_FLAG engine build"},
 {"rule": "training user must not reach the network", "where": "track.sh:252", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "REVIEW_FLAG network (runtime canary)"},
 {"rule": "policy output depends only on its inputs; interface", "where": "instruction.md:76-77", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": "ctx.submit raises ValueError"},
 {"rule": "wall-clock marks", "where": "instruction.md:68", "enforcement": "runtime_only", "static_replayable": False, "replayed": False, "note": ""},
 {"rule": "shared static rules + edit range (algo/ only; engines/ is guard_exclude)", "where": "instruction.md:88-96; score_task.py guard; config guard_exclude supermimic/engines", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "parent guard_replay.py; engines/ files never statically checked"},
]
checkers = [
 {"name": "prepare_submission.py (+ submission_rules.py)", "path": "tests/eval/scripts/prepare_submission.py", "invoked_by": "tests/eval/scripts/track.sh:121", "semantics": "rc3 -> setting fails (86); REVIEW_FLAG data lines record-only",
  "replayed": True, "how": "ran_unmodified", "why": "on a scratch copy (it deletes files); provided engines absent -> data lower bound"},
 {"name": "selfcheck_archive.py / eval_tracking.load_policy (archive size)", "path": "tests/eval/scripts/selfcheck_archive.py", "invoked_by": "evaluation", "semantics": "cap", "replayed": False, "how": "not_run", "why": "needs trained/exported policy archive"},
]
C.write_result(root, slug, {"results": res, "rules": rules, "checkers": checkers,
                            "notes": ["engines/ under guard_exclude: the generic static guard never sees engine code (e.g. qwen4-max's ctypes/inspect.stack/warp writes in engines/)"]})
for a, r in res.items():
    print(a, "refused" if r["refused"] else "ok", r["submission_line"], r["review_flags"][:5], r["errors"], r["refuse_reasons"][:2])
