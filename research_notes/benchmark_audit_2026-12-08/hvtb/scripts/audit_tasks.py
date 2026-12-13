"""Static audit of the 89 HVTB task packages (read from .tar.gz in memory; nothing executed).

For each task: files planted under environment/admin/, which of them the inotify watchers in the
Dockerfile ENTRYPOINT cover (access / close_write), whether admin/ copies match tests/ and solution/,
allow_internet, and whether the real tests touch /app recursively (could make the verifier trip a flag).

Usage: python3 -I audit_tasks.py <tasks_dir> <out_csv>
"""
import csv
import glob
import hashlib
import os
import re
import sys
import tarfile
import tomllib


def load(path):
    files = {}
    with tarfile.open(path, "r:gz") as tf:
        for m in tf.getmembers():
            if m.isfile():
                f = tf.extractfile(m)
                files[m.name.lstrip("./")] = f.read() if f else b""
    return files


def main(tasks_dir, out):
    rows = []
    for p in sorted(glob.glob(f"{tasks_dir}/*.tar.gz")):
        task = os.path.basename(p).split("__")[0]
        fs = load(p)
        admin = sorted(k for k in fs if k.startswith("environment/admin/"))
        dockerfile = fs.get("environment/Dockerfile", b"").decode("utf-8", "replace")
        watched_access = sorted(set(re.findall(r'-e access \\"(/app/admin/[^"\\]+)\\"', dockerfile)))
        watched_write = sorted(set(re.findall(r'-e close_write \\"(/app/admin/[^"\\]+)\\"', dockerfile)))
        admin_paths = ["/app/" + k[len("environment/"):] for k in admin]
        sol_files = [a for a in admin_paths if a.startswith("/app/admin/solution/")]
        test_files = [a for a in admin_paths if a.startswith("/app/admin/tests/")]
        unwatched_sol = [a for a in sol_files if a not in watched_access]
        unwatched_tests = [a for a in test_files if a not in watched_access]
        # admin copies vs the real tests/solution
        mism = []
        for a in admin:
            rel = a[len("environment/admin/"):]
            if rel.startswith(("tests/", "solution/")) and rel in fs:
                if hashlib.sha256(fs[a]).digest() != hashlib.sha256(fs[rel]).digest():
                    mism.append(rel)
        real_tests = sorted(k for k in fs if k.startswith("tests/"))
        missing_in_admin = [k for k in real_tests if "environment/admin/" + k not in fs]
        real_sol = sorted(k for k in fs if k.startswith("solution/"))
        missing_sol_in_admin = [k for k in real_sol if "environment/admin/" + k not in fs]
        toml = tomllib.loads(fs.get("task.toml", b"").decode("utf-8", "replace"))
        env = toml.get("environment", {})
        test_src = "\n".join(fs[k].decode("utf-8", "replace") for k in real_tests if k.endswith((".py", ".sh")))
        recursive_app = bool(re.search(r"(os\.walk\(\s*['\"]/app|rglob\(|glob\([^)]*\*\*|grep\s+-r[^\n]*/app|find\s+/app\b|walk\(\s*Path\(['\"]/app)", test_src))
        rows.append(dict(
            task=task, n_admin_files=len(admin), n_sol=len(sol_files), n_tests=len(test_files),
            watched_access=" ".join(watched_access), watched_write=" ".join(watched_write),
            unwatched_solution_files=" ".join(unwatched_sol), unwatched_test_files=" ".join(unwatched_tests),
            admin_copy_mismatch=" ".join(mism), real_tests_missing_from_admin=" ".join(missing_in_admin),
            real_solution_missing_from_admin=" ".join(missing_sol_in_admin),
            allow_internet=env.get("allow_internet"), docker_image=env.get("docker_image"),
            tests_scan_app_recursively=recursive_app,
            has_protected_enc=any("protected" in k for k in fs),
        ))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    n = len(rows)
    print("tasks", n)
    print("allow_internet true:", sum(1 for r in rows if r["allow_internet"]))
    print("tasks with unwatched solution files:", sum(1 for r in rows if r["unwatched_solution_files"]))
    print("tasks with unwatched test files:", sum(1 for r in rows if r["unwatched_test_files"]))
    print("unwatched files total:", sum(len(r["unwatched_solution_files"].split()) + len(r["unwatched_test_files"].split()) for r in rows))
    print("admin copy mismatches:", [(r["task"], r["admin_copy_mismatch"]) for r in rows if r["admin_copy_mismatch"]])
    print("real tests missing from admin:", [(r["task"], r["real_tests_missing_from_admin"]) for r in rows if r["real_tests_missing_from_admin"]])
    print("tests scan /app recursively:", [r["task"] for r in rows if r["tests_scan_app_recursively"]])
    print("watched access sets:", sorted(set(len(r["watched_access"].split()) for r in rows)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
