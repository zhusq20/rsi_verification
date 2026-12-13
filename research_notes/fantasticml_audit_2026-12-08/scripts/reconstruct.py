"""Reconstruct every submitted file from the website's code.json.

Usage: python3 -I reconstruct.py <fml_root> <out_root>

For each <slug>/<agent>/code.json:
  * file with `code` (new file): written verbatim.
  * file with `diff`: applied to tests/meta/pristine/<file> of the mapped task.
    Strict application: each hunk must match the pristine at its stated old
    line number (context + removed lines byte-exact). If strict fails we try
    an offset search (whole-file) and record it as 'fuzzy'. If that fails, the
    file is recorded as failed.
Each pair gets a workspace: <out_root>/ws/<slug>/<agent>/ = copy of the
task's pristine/ tree with the reconstructed files laid over it.
Writes <out_root>/recon_report.json.
"""
import json
import os
import re
import shutil
import sys

root, out = sys.argv[1], sys.argv[2]
s2t = json.load(open(os.path.join(root, "slug2task.json")))
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def split_keep(text):
    # lines with their terminators
    return text.splitlines(keepends=True)


def parse_hunks(diff):
    lines = diff.split("\n")
    # trailing "" from a final newline
    if lines and lines[-1] == "":
        lines = lines[:-1]
    assert lines[0].startswith("--- ") and lines[1].startswith("+++ "), lines[:2]
    hunks = []
    cur = None
    for ln in lines[2:]:
        m = HUNK.match(ln)
        if m:
            cur = {"old_start": int(m.group(1)), "old_len": int(m.group(2) or 1),
                   "new_start": int(m.group(3)), "new_len": int(m.group(4) or 1), "ops": []}
            hunks.append(cur)
            continue
        if cur is None:
            raise ValueError("line before first hunk: %r" % ln[:80])
        if ln.startswith("\\"):
            # "\ No newline at end of file" applies to the previous op
            cur["ops"][-1] = (cur["ops"][-1][0], cur["ops"][-1][1], True)
            continue
        tag, body = (ln[:1], ln[1:]) if ln else (" ", "")
        if tag not in " +-":
            raise ValueError("bad diff line: %r" % ln[:80])
        cur["ops"].append((tag, body, False))
    return hunks


POSITIONAL = False
DRIFT = []


def apply(pristine_text, diff):
    old = pristine_text.split("\n")
    # represent as list of line strings without terminators; track final newline
    old_final_nl = pristine_text.endswith("\n")
    if old_final_nl:
        old = old[:-1]
    hunks = parse_hunks(diff)
    new = []
    pos = 0  # index into old
    fuzzy = 0
    new_final_nl = old_final_nl
    for h in hunks:
        src = [b for t, b, _ in h["ops"] if t in " -"]
        dst = [b for t, b, _ in h["ops"] if t in " +"]
        n_old = len(src)
        n_new = len(dst)
        if n_old != h["old_len"] or n_new != h["new_len"]:
            raise ValueError("hunk length mismatch %s vs %d/%d" % (h, n_old, n_new))
        start = h["old_start"] - 1 if h["old_len"] else h["old_start"]
        drift_here = []
        if old[start:start + n_old] != src:
            # offset search
            found = None
            for off in range(pos, len(old) - n_old + 1):
                if old[off:off + n_old] == src:
                    found = off
                    break
            if found is None:
                if not POSITIONAL:
                    raise ValueError("hunk @@-%d does not match pristine" % h["old_start"])
                # positional fallback: the website's starter drifted from the repo
                # pristine. Apply at the stated position; context lines take the
                # repo pristine's text (the agent did not change them).
                seg = old[start:start + n_old]
                if len(seg) != n_old:
                    raise ValueError("positional: hunk runs past end of pristine")
                drift_here = [(start + i + 1, a, b) for i, (a, b) in enumerate(zip(src, seg)) if a != b]
                dst = []
                k = 0
                for t, b, _ in h["ops"]:
                    if t == " ":
                        dst.append(seg[k]); k += 1
                    elif t == "-":
                        k += 1
                    else:
                        dst.append(b)
                DRIFT.extend(drift_here)
            else:
                start = found
                fuzzy += 1
        if start < pos:
            raise ValueError("overlapping hunks")
        new.extend(old[pos:start])
        new.extend(dst)
        pos = start + n_old
        # no-newline markers
        for t, b, nonl in h["ops"]:
            if nonl and t in " +":
                new_final_nl = False
            if nonl and t == "-" and pos == len(old):
                new_final_nl = True
    new.extend(old[pos:])
    text = "\n".join(new) + ("\n" if new_final_nl and new else "")
    return text, fuzzy, len(hunks)


def verify(pristine_text, new_text, diff):
    """Re-diff check: the + lines in the diff must all be present in order in new_text."""
    plus = [ln[1:] for ln in diff.split("\n")[2:] if ln.startswith("+")]
    newl = new_text.split("\n")
    j = 0
    for p in plus:
        while j < len(newl) and newl[j] != p:
            j += 1
        if j == len(newl):
            return False
        j += 1
    return True


report = []
for slug in sorted(os.listdir(os.path.join(root, "site", "all"))):
    sdir = os.path.join(root, "site", "all", slug)
    if not os.path.isdir(sdir) or slug not in s2t:
        continue
    task = s2t[slug]
    tdir = os.path.join(root, "repo", "tasks", task)
    pri_root = os.path.join(tdir, "tests", "meta", "pristine")
    for agent in sorted(os.listdir(sdir)):
        cj = os.path.join(sdir, agent, "code.json")
        if not os.path.isfile(cj):
            continue
        ws = os.path.join(out, "ws", slug, agent)
        if os.path.exists(ws):
            shutil.rmtree(ws)
        shutil.copytree(pri_root, ws)
        files = json.load(open(cj))["files"]
        for f in files:
            rel = f["file"]
            assert not rel.startswith("/") and ".." not in rel.split("/"), rel
            rec = {"slug": slug, "task": task, "agent": agent, "file": rel}
            dst = os.path.join(ws, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if f.get("code") is not None:
                rec["kind"] = "code"
                rec["new_file"] = not os.path.exists(os.path.join(pri_root, rel))
                with open(dst, "w", newline="") as fh:
                    fh.write(f["code"])
                rec["status"] = "ok"
            else:
                rec["kind"] = "diff"
                try:
                    pt = open(os.path.join(pri_root, rel), newline="").read()
                    POSITIONAL = False
                    DRIFT.clear()
                    try:
                        nt, fuzzy, nh = apply(pt, f["diff"])
                    except ValueError as e1:
                        POSITIONAL = True
                        nt, fuzzy, nh = apply(pt, f["diff"])
                        rec["strict_error"] = str(e1)[:200]
                        rec["starter_drift"] = [(ln, a[:160], b[:160]) for ln, a, b in DRIFT]
                        POSITIONAL = False
                    rec["hunks"] = nh
                    rec["fuzzy_hunks"] = fuzzy
                    rec["verified"] = verify(pt, nt, f["diff"])
                    rec["status"] = ("ok" if fuzzy == 0 and rec["verified"] else "fuzzy") if not rec.get("starter_drift") else "positional"
                    with open(dst, "w", newline="") as fh:
                        fh.write(nt)
                except Exception as e:  # noqa
                    rec["status"] = "failed"
                    rec["error"] = str(e)[:300]
            report.append(rec)

json.dump(report, open(os.path.join(out, "recon_report.json"), "w"), indent=1)
from collections import Counter
print(Counter((r["kind"], r["status"]) for r in report))
for r in report:
    if r["status"] != "ok":
        print(r)
