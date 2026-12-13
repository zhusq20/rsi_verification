"""Read selected small files straight from the partial git clone's object store into one jsonl (no checkout).

Usage: python3 -I git_extract.py <repo_dir> <listing.jsonl> <out.jsonl> <path_regex> [max_size]
Lazy fetching of missing (large) blobs is blocked with GIT_ALLOW_PROTOCOL=file, so only blobs that came with the
--filter=blob:limit clone are read; files over max_size (from the HF listing) are not requested at all.
Output lines: {"path", "size", "text"}.
"""
import json
import os
import re
import subprocess
import sys


def main():
    repo, listing, out, pat = sys.argv[1], sys.argv[2], sys.argv[3], re.compile(sys.argv[4])
    max_size = int(sys.argv[5]) if len(sys.argv) > 5 else 20000
    sizes = {}
    for line in open(listing):
        r = json.loads(line)
        sizes[r["path"]] = r["size"] or 0
    env = dict(os.environ, GIT_ALLOW_PROTOCOL="file", GIT_TERMINAL_PROMPT="0")
    tree = subprocess.run(["git", "-C", repo, "ls-tree", "-r", "-z", "HEAD"], capture_output=True, env=env,
                          check=True).stdout
    want = []
    for ent in tree.split(b"\0"):
        if not ent:
            continue
        meta, path = ent.split(b"\t", 1)
        mode, typ, oid = meta.split()
        path = path.decode("utf-8", "replace")
        if typ != b"blob" or not pat.search(path):
            continue
        if sizes.get(path, 10 ** 12) > max_size:
            continue
        want.append((oid.decode(), path))
    print("blobs wanted", len(want), file=sys.stderr)
    p = subprocess.Popen(["git", "-C", repo, "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         env=env)
    missing = 0
    with open(out, "w") as f:
        for oid, path in want:
            p.stdin.write((oid + "\n").encode())
            p.stdin.flush()
            header = p.stdout.readline().decode().split()
            if len(header) < 3 or header[1] == "missing":
                missing += 1
                f.write(json.dumps({"path": path, "size": sizes.get(path), "text": None}) + "\n")
                continue
            n = int(header[2])
            data = p.stdout.read(n)
            p.stdout.read(1)
            f.write(json.dumps({"path": path, "size": n, "text": data.decode("utf-8", "replace")}) + "\n")
    p.stdin.close()
    p.wait()
    print("missing", missing, file=sys.stderr)


if __name__ == "__main__":
    main()
