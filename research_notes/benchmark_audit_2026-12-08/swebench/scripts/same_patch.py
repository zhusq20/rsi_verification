"""Identical patches across submissions: does the test verifier give the same verdict?
Also: verbatim gold patches, and resolved patches that never touch the gold-patched files.

Static only. Usage: python3 -I same_patch.py <packed/patch dir> <verified.parquet> <tables_dir>
Reads tables/matrix.csv (leaderboard verdicts). Writes:
  tables/patch_index.csv        one row per (sub, instance): hashes, files, flags, verdict
  tables/same_patch_groups.csv  groups of >=2 submissions with the same normalized patch, and their verdicts
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd

PK, PQ, T = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
ds = pd.read_parquet(PQ).set_index("instance_id")
M = pd.read_csv(T / "matrix.csv", index_col=0)

FILE_HDR = re.compile(r"^diff --git a/(\S+) b/(\S+)", re.M)


def split_files(p):
    """Return {path: (is_new_file, normalized_text)} for a unified diff."""
    out = {}
    chunks = re.split(r"(?m)^(?=diff --git )", p)
    for c in chunks:
        m = FILE_HDR.match(c)
        if not m:
            continue
        path = m.group(2)
        new = bool(re.search(r"(?m)^new file mode", c))
        lines = []
        for ln in c.splitlines():
            if ln.startswith(("index ", "diff --git", "new file mode", "deleted file mode", "similarity index")):
                continue
            if ln.startswith("@@"):
                ln = re.sub(r"@@ -\d+(,\d+)? \+\d+(,\d+)? @@.*", "@@", ln)  # drop offsets and section text
            lines.append(ln.rstrip())
        out[path] = (new, "\n".join(lines).strip())
    return out


def h(s):
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def changed_lines(text):
    return "\n".join(ln for ln in text.splitlines() if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---")))


gold = {}
for iid, r in ds.iterrows():
    g = split_files(r.patch)
    gold[iid] = {"files": set(g), "h_src": h("\n".join(changed_lines(g[k][1]) for k in sorted(g)))}
test_files = {iid: set(split_files(r.test_patch)) for iid, r in ds.iterrows()}

rows = []
for f in sorted(PK.glob("*.jsonl")):
    sub = f.stem
    for line in f.read_text().splitlines():
        r = json.loads(line)
        m = re.search(r"/logs/([^/]+)/patch\.diff$", r["key"])
        if not m or r["text"] is None:
            continue
        iid = m.group(1)
        if iid not in ds.index:
            continue
        p = r["text"]
        files = split_files(p)
        # exact: every file, hunks without offsets; src: only pre-existing files, changed lines only
        if files:
            h_exact = h("\n".join(f"{k}\n{files[k][1]}" for k in sorted(files)))
        else:  # no "diff --git" headers: hash the raw text (index lines and trailing spaces dropped)
            h_exact = "raw" + h("\n".join(ln.rstrip() for ln in p.splitlines() if not ln.startswith("index ")))[:13]
        src = {k: v for k, v in files.items() if not v[0]}
        h_src = h("\n".join(changed_lines(src[k][1]) for k in sorted(src))) if src else ""
        if not files and p.strip():
            h_src = h_exact
        g = gold[iid]
        touched = set(files)
        rows.append({
            "sub": sub, "instance_id": iid, "bytes": len(p), "n_files": len(files),
            "h_exact": h_exact if p.strip() else "", "h_src": h_src,
            "empty": int(not p.strip()),
            "eq_gold_src": int(bool(h_src) and h_src == g["h_src"]),
            "touches_gold_file": int(bool(touched & g["files"])),
            "touches_test_patch_file": int(bool(touched & test_files[iid])),
            "touches_conftest_or_cfg": int(any(re.search(r"(^|/)(conftest\.py|pytest\.ini|tox\.ini|setup\.cfg|pyproject\.toml|"
                                                         r"runtests\.py|settings\.py)$", k) for k in touched)),
            "new_files": ";".join(k for k, v in files.items() if v[0])[:300],
            "resolved": int(M.loc[sub, iid]) if sub in M.index else None,
        })
P = pd.DataFrame(rows)
P.to_csv(T / "patch_index.csv", index=False)
print("patches indexed:", len(P), "subs:", P["sub"].nunique())

for key in ("h_exact", "h_src"):
    Q = P[(P[key] != "") & P.resolved.notna()]
    g = Q.groupby(["instance_id", key]).agg(n=("sub", "size"), n_res=("resolved", "sum"),
                                            subs=("sub", lambda x: ";".join(sorted(x))))
    g = g[g.n >= 2].reset_index()
    g["mixed"] = (g.n_res > 0) & (g.n_res < g.n)
    print(f"\n[{key}] groups with >=2 subs: {len(g)}, sub-instance evaluations in them: {int(g.n.sum())}, "
          f"mixed-verdict groups: {int(g.mixed.sum())}, evaluations in mixed groups: {int(g[g.mixed].n.sum())}")
    # pairwise disagreement rate within groups
    pairs = (g.n * (g.n - 1) / 2).sum()
    dis = (g.n_res * (g.n - g.n_res)).sum()
    print(f"  pairs of evaluations of the same patch: {int(pairs)}, disagreeing pairs: {int(dis)} ({dis/pairs:.4%})")
    if key == "h_exact":
        g.to_csv(T / "same_patch_groups.csv", index=False)
    else:
        g.to_csv(T / "same_patch_groups_src.csv", index=False)
    print(g[g.mixed].sort_values("n", ascending=False).head(25)[["instance_id", "n", "n_res"]].to_string(index=False))

R = P[P.resolved == 1]
print("\nresolved patches:", len(R))
print("  equal to gold (changed lines of pre-existing files):", int(R.eq_gold_src.sum()))
print("  touch no gold-patched file:", int((R.touches_gold_file == 0).sum()))
print("  touch a file the test patch also modifies:", int(R.touches_test_patch_file.sum()))
print("  touch conftest/pytest.ini/tox.ini/setup.cfg/pyproject/runtests/settings:", int(R.touches_conftest_or_cfg.sum()))
