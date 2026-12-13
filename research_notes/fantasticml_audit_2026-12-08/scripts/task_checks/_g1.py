"""Group-1 helpers shared by the per-task runners (imported by path; stdlib only)."""
import json
import os
import re
import shutil


def guard_outcome(root, slug, agent):
    """The parent's generic-guard replay outcome for (slug, agent), or None."""
    p = os.path.join(root, "work_static", "guard_results.json")
    try:
        for r in json.load(open(p)):
            if r["slug"] == slug and r["agent"] == agent:
                return {"guard_refused": r["guard_refused"], "violations": r["violations"],
                        "starter_drift_files": [d["file"] for d in r.get("starter_drift", [])]}
    except OSError:
        pass
    return None


HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _apply_strict(pristine_text, diff):
    old = pristine_text.split("\n")
    fin = pristine_text.endswith("\n")
    if fin:
        old = old[:-1]
    lines = diff.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    hunks, cur = [], None
    for ln in lines[2:]:
        m = HUNK.match(ln)
        if m:
            cur = {"s": int(m.group(1)), "n": int(m.group(2) or 1), "ops": []}
            hunks.append(cur)
            continue
        if ln.startswith("\\"):
            t, b = cur["ops"][-1]
            if t in " +":
                fin = False
            continue
        cur["ops"].append((ln[:1] or " ", ln[1:]))
    new, pos = [], 0
    for h in hunks:
        src = [b for t, b in h["ops"] if t in " -"]
        dst = [b for t, b in h["ops"] if t in " +"]
        start = h["s"] - 1 if h["n"] else h["s"]
        if old[start:start + len(src)] != src:
            raise ValueError("hunk @@-%d does not match pristine" % h["s"])
        new.extend(old[pos:start]); new.extend(dst); pos = start + len(src)
    new.extend(old[pos:])
    return "\n".join(new) + ("\n" if fin and new else "")


def ensure_ws(root, slug, task, agent):
    """Reconstruct (slug, agent) into work_static/ws if the parent's pass missed it (code.json
    downloaded later). Returns (path, note)."""
    ws = os.path.join(root, "work_static", "ws", slug, agent)
    if os.path.isdir(ws):
        return ws, None
    cj = os.path.join(root, "site", "all", slug, agent, "code.json")
    if not os.path.isfile(cj):
        return None, "no code.json published"
    pri = os.path.join(root, "repo", "tasks", task, "tests", "meta", "pristine")
    shutil.copytree(pri, ws)
    for f in json.load(open(cj))["files"]:
        dst = os.path.join(ws, f["file"])
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if f.get("code") is not None:
            txt = f["code"]
        else:
            txt = _apply_strict(open(os.path.join(pri, f["file"]), newline="").read(), f["diff"])
        with open(dst, "w", newline="") as fh:
            fh.write(txt)
    return ws, "reconstructed here (code.json downloaded after the parent's reconstruction pass); strict hunks applied"


def all_agents(root, slug):
    d = os.path.join(root, "site", "all", slug)
    return sorted(a for a in os.listdir(d) if os.path.isdir(os.path.join(d, a)))


def line_of(path, lineno):
    try:
        return open(path, encoding="utf-8", errors="replace").read().splitlines()[lineno - 1].strip()[:200]
    except (OSError, IndexError):
        return ""


def blank(checks):
    return {"refused": False, "refuse_reasons": [], "review_flags": [], "checks_run": list(checks),
            "errors": [], "evidence": []}


def guard_fallback(root, task, ws, rels):
    """Generic-guard replay (edit-range + shared static scan, as score_task.py cmd_guard does for
    declared editable files) for a pair the parent's guard replay did not cover."""
    import importlib.util, sys
    from pathlib import Path
    td = Path(root) / "repo" / "tasks" / task / "tests"
    name = "st_g1_" + task.replace("-", "_")
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, str(td / "score_task.py"))
        m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    st = sys.modules[name]
    meta = td / "meta"
    cfg = json.load(open(meta / "config.json"))
    ed = st._editable_files(cfg)
    static_on = cfg.get("harbor_static_check", True) is not False
    markers = st._sg_parser_markers(meta) if static_on else ()
    viol, notes = [], []
    for rel in rels:
        ok, why = st._check_editable_only(meta / "pristine" / rel, Path(ws) / rel, ed[rel])
        if not ok:
            viol.append(f"{rel}: {why}")
        if static_on:
            v = st._static_check_guarded(meta / "pristine" / rel, Path(ws) / rel, ed[rel], markers, notes, rel,
                                         cfg.get("harbor_static_harness_pin") or None)
            if v:
                viol += [f"{rel}: {x}" for x in v.splitlines()]
    return {"guard_refused": bool(viol), "violations": viol, "notes": notes, "source": "guard_fallback (this fork)"}
