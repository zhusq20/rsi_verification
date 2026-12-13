"""Download the files of selected run dirs of the HF dataset into <outdir>/<path> (for reading by hand).

Usage: python3 -I hf_fetch_case.py <listing.jsonl> <outdir> <regex> [max_file_bytes]
Files larger than max_file_bytes (default 40 MB) are skipped. Existing files are not fetched again.
Paths are taken from the listing only and checked to stay inside <outdir>.
"""
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

BASE = "https://huggingface.co/datasets/aisa-group/PostTrainBench-Trajectories/resolve/main/"
UA = {"User-Agent": "trace-audit-script/0.1"}


def main():
    listing, outdir, pat = sys.argv[1], os.path.realpath(sys.argv[2]), re.compile(sys.argv[3])
    cap = int(sys.argv[4]) if len(sys.argv) > 4 else 40_000_000
    seen = {}
    for line in open(listing):
        r = json.loads(line)
        seen[r["path"]] = r["size"] or 0
    todo = [(p, s) for p, s in sorted(seen.items()) if pat.search(p) and s <= cap]
    print("files", len(todo), "bytes", sum(s for _, s in todo), file=sys.stderr)
    for p, s in todo:
        dst = os.path.realpath(os.path.join(outdir, p))
        if not dst.startswith(outdir + os.sep):
            print("skip unsafe path", p, file=sys.stderr)
            continue
        if os.path.exists(dst) and os.path.getsize(dst) == s:
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        for attempt in range(10):
            try:
                req = urllib.request.Request(BASE + urllib.parse.quote(p), headers=UA)
                with urllib.request.urlopen(req, timeout=300) as r, open(dst, "wb") as f:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b)
                break
            except Exception as e:  # noqa: BLE001
                code = getattr(e, "code", None)
                print("retry", attempt, p, e, file=sys.stderr, flush=True)
                time.sleep(60 if code == 429 else 3 * (attempt + 1))


if __name__ == "__main__":
    main()
