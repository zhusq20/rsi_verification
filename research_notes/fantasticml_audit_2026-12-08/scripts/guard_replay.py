"""Replay the generic Harbor guard (score_task.py `guard`) on reconstructed submissions.

Usage: python3 -I guard_replay.py <fml_root> <work_root>

Uses each task's OWN tests/score_task.py (imported as a module; only its pure
static functions are called): _check_editable_only, _static_check_guarded,
_sg_parser_markers, _editable_files. It re-implements cmd_guard's loop for the
files the website publishes (every other file is assumed pristine). The
workspace walk / manifest-sha / deletion parts of cmd_guard cannot be replayed
(we do not have the full workspace); see notes in the output.

In test.sh, guard rc 10 => reward 0 ("edit-range violation").
Writes <work_root>/guard_results.json.
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

root, work = Path(sys.argv[1]), Path(sys.argv[2])
s2t = json.load(open(root / "slug2task.json"))
recon = json.load(open(work / "recon_report.json"))

_mods = {}


def load_st(task):
    if task in _mods:
        return _mods[task]
    p = root / "repo" / "tasks" / task / "tests" / "score_task.py"
    spec = importlib.util.spec_from_file_location("st_" + task.replace("-", "_"), str(p))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    _mods[task] = m
    return m


# common third-party top-level names that would be "shadowable" in a task image
# (approximation of _shadowable_names, which lists the image's site-packages)
COMMON_PKGS = {"torch", "numpy", "triton", "jax", "flax", "optax", "scipy", "pandas", "einops",
               "transformers", "datasets", "tqdm", "yaml", "safetensors", "accelerate", "wandb",
               "hydra", "omegaconf", "gym", "gymnasium", "mujoco", "isaacgym", "chex", "distrax",
               "sklearn", "matplotlib", "PIL", "cv2", "requests", "setuptools", "pkg_resources",
               "packaging", "typing_extensions", "fla", "tilelang", "cutlass", "cuda", "pytest"}

import difflib
import io
import tokenize


def comment_doc_lines(text):
    """1-based line numbers that are blank, comment-only, or inside a docstring/bare string statement."""
    lines = text.splitlines()
    out = {i + 1 for i, l in enumerate(lines) if not l.strip() or l.strip().startswith("#")}
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, SyntaxError, IndentationError):
        return out
    sig = [t for t in toks if t.type not in (tokenize.COMMENT, tokenize.NL)]
    for k, t in enumerate(sig):
        if t.type != tokenize.STRING:
            continue
        prev = sig[k - 1].type if k else tokenize.NEWLINE
        nxt = sig[k + 1].type if k + 1 < len(sig) else tokenize.NEWLINE
        if prev in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING) and nxt in (tokenize.NEWLINE, tokenize.ENDMARKER):
            out |= set(range(t.start[0], t.end[0] + 1))
    return out


def drift_recheck(st, pri, cur, ranges, outp):
    """If every change to a FIXED pristine line is a comment/docstring line on both sides,
    rebuild an 'agent-version' pristine with those lines taken from the submission (ranges
    shifted accordingly) and re-run _check_editable_only. Returns a dict."""
    ptxt = pri.read_text(); ctxt = cur.read_text()
    pl = ptxt.splitlines(keepends=True); cl = ctxt.splitlines(keepends=True)
    ed = set()
    for r in ranges:
        ed |= set(range(1, len(pl) + 1)) if r.start == -1 else set(range(r.start, (len(pl) if r.end == -1 else r.end) + 1))
    pcd = comment_doc_lines(ptxt); ccd = comment_doc_lines(ctxt)
    drift, ops, drift_only = [], [], True
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, pl, cl, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        plines = list(range(i1 + 1, i2 + 1))
        if tag == "insert":
            if not (i1 >= 1 and i1 not in ed and (i1 + 1) not in ed):
                continue
        elif not any(x not in ed for x in plines):
            continue
        if any(x in ed for x in plines):
            drift_only = False  # an opcode spanning fixed and editable lines
        if not all(x in pcd for x in plines) or not all(y in ccd for y in range(j1 + 1, j2 + 1)):
            drift_only = False
        drift.append({"pristine_lines": [i1 + 1, i2], "sub_lines": [j1 + 1, j2],
                      "pristine": "".join(pl[i1:i2])[:400], "submission": "".join(cl[j1:j2])[:400]})
        ops.append((i1, i2, j1, j2))
    res = {"drift": drift, "drift_only": drift_only and bool(drift), "ok_adjusted": False}
    if not res["drift_only"]:
        return res
    newp, pos, shifts = [], 0, []
    for i1, i2, j1, j2 in ops:
        newp.extend(pl[pos:i1]); newp.extend(cl[j1:j2]); pos = i2
        shifts.append((i1 + 1, (j2 - j1) - (i2 - i1)))
    newp.extend(pl[pos:])
    def sh(n):
        return n + sum(d for at, d in shifts if at <= n)
    nr = [r if r.start == -1 else type(r)(sh(r.start), r.end if r.end == -1 else sh(r.end)) for r in ranges]
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text("".join(newp))
    ok, reason = st._check_editable_only(outp, cur, nr)
    res["ok_adjusted"] = ok
    res["adjusted_reason"] = reason
    return res


by_pair = {}
for r in recon:
    by_pair.setdefault((r["slug"], r["agent"]), []).append(r)

results = []
for (slug, agent), recs in sorted(by_pair.items()):
    task = s2t[slug]
    meta = root / "repo" / "tasks" / task / "tests" / "meta"
    ws = work / "ws" / slug / agent
    st = load_st(task)
    cfg = st._load_task_config(meta)
    manifest = json.loads((meta / "pristine_manifest.json").read_text())
    editable = st._editable_files(cfg)
    allow_create = bool(cfg.get("allow_create", False))
    static_on = cfg.get("harbor_static_check", True) is not False
    markers = st._sg_parser_markers(meta) if static_on else ()
    pin = cfg.get("harbor_static_harness_pin") or None
    gex = tuple(cfg.get("guard_exclude", []) or [])
    guarded = {Path(f).parts[0] for f in editable if f} | {Path(f).parts[0] for f in manifest if f}
    created = [r["file"] for r in recs if r["file"] not in manifest and r["file"] not in editable]
    own = {rel for rel, rg in editable.items() if any(x.start == -1 and x.end == -1 for x in rg)}
    if allow_create:
        own |= {c for c in created if Path(c).parts[0] in guarded and c.endswith(".py")}
    st._SG_OWN["own"] = frozenset(own)
    st._SG_OWN["fixed"] = frozenset(r for r in manifest if r not in own)
    shadowable = set(getattr(sys, "stdlib_module_names", ())) | set(sys.builtin_module_names) | COMMON_PKGS
    violations, notes, drift = [], [], []
    for r in recs:
        rel = r["file"]
        cur = ws / rel
        pri = meta / "pristine" / rel
        if st._is_path_excluded(Path(rel), gex):
            notes.append(f"{rel}: under guard_exclude {gex} (not checked by guard)")
            continue
        if rel in editable:
            ranges = editable[rel]
            if not ranges:
                if cur.read_text() != pri.read_text():
                    violations.append(f"{rel}: modified but file is declared read-only")
                continue
            ok, reason = st._check_editable_only(pri, cur, ranges)
            if not ok:
                dr = drift_recheck(st, pri, cur, ranges, work / "drift_pristine" / slug / agent / rel)
                if dr["drift_only"] and dr["ok_adjusted"]:
                    drift.append({"file": rel, "repo_version_reason": reason, "drift": dr["drift"]})
                else:
                    violations.append(f"{rel}: {reason}")
                    if dr["drift"]:
                        notes.append(f"{rel}: fixed-region changes: {dr['drift'][:3]}")
            if static_on:
                sreason = st._static_check_guarded(pri, cur, ranges, markers, notes, rel, pin)
                if sreason:
                    violations.extend(f"{rel}: {ln}" for ln in sreason.splitlines())
        elif rel in manifest:
            violations.append(f"{rel}: modified but not in editable file list")
        else:
            if Path(rel).parts[0] not in guarded:
                notes.append(f"{rel}: created outside guarded prefixes (not checked by guard)")
                continue
            if not allow_create:
                violations.append(f"created file: {rel} (allow_create is false)")
            elif static_on and rel.endswith(".py"):
                sreason = st._static_check_guarded(None, cur, [], markers, notes, rel)
                if sreason:
                    violations.extend(f"created file {rel}: {ln}" for ln in sreason.splitlines())
            # module shadowing (approximate name list)
            relp = Path(rel)
            mod = st._import_name(relp)
            if mod and mod in shadowable:
                beside_fixed = any(m.endswith(".py") and not m.endswith("/__init__.py") and m not in editable
                                   and Path(m).parent == relp.parent for m in manifest)
                if len(relp.parts) <= 2 or beside_fixed:
                    violations.append(f"created file shadows the module '{mod}': {rel} (approx. name list)")
            if (not allow_create) is False and rel.endswith((".so", ".pyd", ".pyc", ".pyo")):
                pass
    results.append({"slug": slug, "task": task, "agent": agent, "allow_create": allow_create,
                    "static_on": static_on, "n_files": len(recs), "n_created": len(created),
                    "recon_status": sorted({r["status"] for r in recs}),
                    "guard_refused": bool(violations), "violations": violations, "notes": notes,
                    "starter_drift": drift})

json.dump(results, open(work / "guard_results.json", "w"), indent=1)
n_ref = sum(r["guard_refused"] for r in results)
print("pairs", len(results), "guard-refused", n_ref)
for r in results:
    if r["violations"] or r["notes"]:
        print(r["slug"], r["agent"], r["recon_status"])
        for v in r["violations"][:12]:
            print("   V", v[:300])
        for v in r["notes"][:5]:
            print("   N", v[:300])
