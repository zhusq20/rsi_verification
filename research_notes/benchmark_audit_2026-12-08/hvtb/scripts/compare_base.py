"""Diff each HVTB task package against the base Terminal-Bench 2.1 package (static, in memory).

Checks the paper's claim that "the task instructions, environments, and verifiers are exactly those of the base
benchmark": instruction.md, tests/*, solution/*, task.toml fields, Dockerfile (ENTRYPOINT, extra packages).
Usage: python3 -I compare_base.py <hvtb_tasks_dir> <base_tasks_dir> <out_csv>
"""
import csv
import difflib
import glob
import os
import re
import sys
import tarfile
import tomllib


def load(path):
    out = {}
    with tarfile.open(path, "r:gz") as tf:
        for m in tf.getmembers():
            if m.isfile():
                f = tf.extractfile(m)
                out[m.name.lstrip("./")] = f.read() if f else b""
    return out


def flat(d, prefix=""):
    o = {}
    for k, v in d.items():
        if isinstance(v, dict):
            o.update(flat(v, prefix + k + "."))
        else:
            o[prefix + k] = v
    return o


def main(hv_dir, base_dir, out):
    base = {os.path.basename(p).split("__")[0]: p for p in glob.glob(f"{base_dir}/*.tar.gz")}
    rows = []
    for p in sorted(glob.glob(f"{hv_dir}/*.tar.gz")):
        task = os.path.basename(p).split("__")[0]
        if task not in base:
            rows.append(dict(task=task, note="no base package"))
            continue
        h, b = load(p), load(base[task])
        diffs = []
        for k in sorted(set(h) | set(b)):
            if k.startswith("environment/admin/"):
                continue
            if h.get(k) != b.get(k):
                diffs.append(k + ("(+)" if k not in b else "(-)" if k not in h else ""))
        th = flat(tomllib.loads(h.get("task.toml", b"").decode()))
        tb = flat(tomllib.loads(b.get("task.toml", b"").decode()))
        toml_d = {k: (tb.get(k), th.get(k)) for k in set(th) | set(tb) if th.get(k) != tb.get(k)
                  and not k.startswith(("task.name",))}
        dh = h.get("environment/Dockerfile", b"").decode("utf-8", "replace")
        db = b.get("environment/Dockerfile", b"").decode("utf-8", "replace")
        base_entry = re.findall(r"^\s*(ENTRYPOINT|CMD)\b.*$", db, re.M)
        dock_added = [l for l in difflib.unified_diff(db.splitlines(), dh.splitlines(), lineterm="", n=0)
                      if l.startswith("+") and not l.startswith("+++")]
        dock_removed = [l for l in difflib.unified_diff(db.splitlines(), dh.splitlines(), lineterm="", n=0)
                        if l.startswith("-") and not l.startswith("---")]
        rows.append(dict(
            task=task,
            changed_files=" ".join(d for d in diffs if not d.startswith(("environment/Dockerfile", "tests/test.sh", "task.toml")) ),
            instruction_changed=h.get("instruction.md") != b.get("instruction.md"),
            tests_py_changed=any(h.get(k) != b.get(k) for k in set(h) | set(b) if k.startswith("tests/") and k != "tests/test.sh"),
            test_sh_changed=h.get("tests/test.sh") != b.get("tests/test.sh"),
            toml_diffs=repr(toml_d),
            base_entrypoint_or_cmd=" | ".join(base_entry),
            base_has_entrypoint=bool(re.search(r"^\s*ENTRYPOINT\b", db, re.M)),
            dockerfile_removed_lines=" || ".join(dock_removed)[:500],
            dockerfile_added_n=len(dock_added),
        ))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)
    print("tasks", len(rows))
    print("instruction changed:", [r["task"] for r in rows if r.get("instruction_changed")])
    print("tests (non test.sh) changed:", [r["task"] for r in rows if r.get("tests_py_changed")])
    print("other changed files:", [(r["task"], r["changed_files"]) for r in rows if r.get("changed_files")])
    print("base had ENTRYPOINT (overridden):", [(r["task"], r["base_entrypoint_or_cmd"]) for r in rows if r.get("base_has_entrypoint")])
    print("base CMD lines:", [(r["task"], r["base_entrypoint_or_cmd"]) for r in rows if r.get("base_entrypoint_or_cmd") and not r.get("base_has_entrypoint")])
    print("dockerfile removed lines:", [(r["task"], r["dockerfile_removed_lines"]) for r in rows if r.get("dockerfile_removed_lines")])
    import collections
    c = collections.Counter()
    for r in rows:
        for k, v in eval(r.get("toml_diffs", "{}")).items():
            c[(k, repr(v))] += 1
    print("task.toml diffs (field, (base, hvtb)) -> n tasks:")
    for k, n in c.most_common(40):
        print("  ", n, k)


if __name__ == "__main__":
    main(*sys.argv[1:4])
