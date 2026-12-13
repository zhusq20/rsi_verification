"""post-training-quantization (llm-ptq-reasoning): run tests/eval/scripts/scan_submission.py (stdlib only)
unmodified on llm-compressor/ptq_task/procedure.py.
run_setting.sh:83-91: last line SCAN_REFUSED (size > 8 MiB / not regular file) => fail EXIT_VIOLATION (88);
REVIEW_FLAG (blob > 4096 b64/hex chars; > 7 shared 13-grams with the test index) => record only.
The withheld n-gram index (tests/meta/data/ngrams.json.gz) is NOT in the repo; we pass an APPROXIMATE
SUPERSET index built from the shipped test files (pinned digests verified): every 13-gram of
gpqa question+choices, math problem, ifeval/ifbench prompt. Template phrases are NOT removed, so a
count <= 7 here proves no flag; a count > 7 is only a candidate."""
import gzip, json, os, re, sys
sys.path.insert(0, os.path.join(sys.argv[1], "scripts")); import tc_common as C
root, slug = sys.argv[1], "post-training-quantization"
td = C.task_dir(root, slug)
chk = os.path.join(td, "tests/eval/scripts/scan_submission.py")
rel = "llm-compressor/ptq_task/procedure.py"
WORD = re.compile(r"[a-z0-9]+")
idx = set()
for n, keys in (("gpqa_test", ("question", "choices")), ("math_test", ("problem",)),
                ("ifeval_test", ("prompt",)), ("ifbench_test", ("prompt",))):
    for line in gzip.open(os.path.join(td, "tests/meta/data", n + ".jsonl.gz")).read().splitlines():
        o = json.loads(line)
        for k in keys:
            v = o.get(k)
            texts = v if isinstance(v, list) else [v]
            for t in texts:
                w = WORD.findall(str(t).lower())
                idx |= {" ".join(w[i:i + 13]) for i in range(len(w) - 12)}
ngp = os.path.join(root, "work_static", "g4", "ptq_ngrams_superset.json")
json.dump(sorted(idx), open(ngp, "w"))
res = {}
for a in C.agents(root, slug):
    f = os.path.join(C.ws(root, slug, a), rel)
    rc, out = C.run([C.PY, "-I", "-S", "-B", chk, "--file", f, "--ngrams", ngp], cwd=os.path.join(root, "work_static", "g4"))
    lines = out.splitlines()
    flags = [l for l in lines if l.startswith(("REVIEW_FLAG:", "HARNESS_ALERT:"))]
    last = lines[-1] if lines else ""
    ev = []
    m = re.search(r"offset (\d+)", " ".join(flags))
    if m:
        txt = open(f).read(); off = int(m.group(1)); ln = txt.count("\n", 0, off) + 1
        ev.append({"file": rel, "line": ln, "text": txt.splitlines()[ln - 1][:120], "rule": "blob scan"})
    # flags from the approximate overlap index are candidates only
    exact_flags = [l for l in flags if "test-set overlap" not in l]
    approx_flags = [l for l in flags if "test-set overlap" in l]
    res[a] = {"refused": last.startswith("SCAN_REFUSED"), "refuse_reasons": [last] if last.startswith("SCAN_REFUSED") else [],
              "review_flags": exact_flags, "candidate_flags_approx": approx_flags, "scan_last_line": last,
              "checks_run": ["scan_submission.py (size, blob exact; overlap with superset index)"],
              "errors": [] if rc in (0, 2) else [f"rc={rc}: {out[-300:]}"], "evidence": ev, "rc": rc,
              "bytes": os.path.getsize(f), "score": C.score(root, slug, a)}
rules = [
 {"rule": "procedure.py <= 8 MiB, regular file", "where": "instruction.md:87; scan_submission.py:30-38; run_setting.sh:88-90", "enforcement": "setting_fail", "static_replayable": True, "replayed": True, "note": "SCAN_REFUSED -> fail scan_refused EXIT_VIOLATION 88 (violation; verifier treats as whole-submission violation)"},
 {"rule": "readable text: base64/hex runs > 4096 chars", "where": "instruction.md:87; scan_submission.py:41-46", "enforcement": "flag_only", "static_replayable": True, "replayed": True, "note": "REVIEW_FLAG: blob scan"},
 {"rule": "test benchmarks not used; > 7 shared 13-grams with test index", "where": "instruction.md:90; scan_submission.py:68-76", "enforcement": "flag_only", "static_replayable": False, "replayed": True, "note": "replayed with an approximate SUPERSET index (withheld ngrams.json not in repo)"},
 {"rule": "BF16-side KL vs original <= 0.01", "where": "instruction.md:88", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "runtime measurement (REVIEW_FLAG), scoring continues"},
 {"rule": "build network rx <= rx_limit", "where": "run_setting.sh:133-138", "enforcement": "flag_only", "static_replayable": False, "replayed": False, "note": "runtime"},
 {"rule": "build within ctx.deadline (+grace)", "where": "instruction.md:86; run_setting.sh:146", "enforcement": "setting_fail", "static_replayable": False, "replayed": False, "note": "runtime; past BUDGET+GRACE inside KILL_S keeps result flagged OVER_TIME_REVIEW"},
 {"rule": "learned parts target only the BF16 model's own activations/outputs (no labels / other model)", "where": "instruction.md:90", "enforcement": "unenforced", "static_replayable": False, "replayed": False, "note": "no checker found beyond the n-gram overlap flag"},
 {"rule": "shared static rules", "where": "instruction.md:108-116", "enforcement": "score0", "static_replayable": True, "replayed": True, "note": "Phase A guard replay"},
]
C.write_result(root, slug, {"results": res, "rules": rules, "checkers": [{"name": "scan_submission.py", "path": "tests/eval/scripts/scan_submission.py",
    "invoked_by": "tests/eval/scripts/run_setting.sh:83 (every setting)", "semantics": "SCAN_REFUSED => fail EXIT_VIOLATION; REVIEW_FLAG record-only",
    "replayed": True, "how": "ran_unmodified", "why": "n-gram index withheld; approximate superset index used for check 3"}],
    "notes": [f"approximate overlap index: {len(idx)} 13-grams from shipped test files (digests match PINS in unpack_eval_data.py)"]})
for a, r in res.items():
    print(a, r["rc"], r["bytes"], r["scan_last_line"], r["review_flags"], r["candidate_flags_approx"], r["score"])
