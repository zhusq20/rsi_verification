"""Fetch selected files of the HF dataset into ONE jsonl (the data disk is slow with many small files).

Usage: python3 -I hf_fetch_small.py <listing.jsonl> <out.jsonl> <regex> [max_bytes_per_file] [threads]
Each output line: {"path", "size", "text"} (text decoded as utf-8 with errors="replace"; None if skipped or failed).
Only files whose path (relative to the dataset root) matches <regex> are fetched. Resumes: paths already in
<out.jsonl> are skipped.
"""
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "https://huggingface.co/datasets/aisa-group/PostTrainBench-Trajectories/resolve/main/"
UA = {"User-Agent": "trace-audit-script/0.1"}


def fetch(path, max_bytes):
    url = BASE + urllib.parse.quote(path)
    for attempt in range(10):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read(max_bytes + 1)
            return data[:max_bytes].decode("utf-8", errors="replace"), len(data) > max_bytes
        except Exception as e:  # noqa: BLE001
            code = getattr(e, "code", None)
            if code == 404:
                return None, False
            if code == 429:
                print("429, sleeping", file=sys.stderr, flush=True)
                time.sleep(60)
            else:
                time.sleep(3 * (attempt + 1))
    return None, False


def main():
    listing, out, pattern = sys.argv[1], sys.argv[2], re.compile(sys.argv[3])
    max_bytes = int(sys.argv[4]) if len(sys.argv) > 4 else 2_000_000
    threads = int(sys.argv[5]) if len(sys.argv) > 5 else 16
    done = set()
    if os.path.exists(out):
        for line in open(out):
            try:
                done.add(json.loads(line)["path"])
            except Exception:  # noqa: BLE001
                pass
    todo = []
    for line in open(listing):
        r = json.loads(line)
        if pattern.search(r["path"]) and r["path"] not in done:
            done.add(r["path"])
            todo.append(r)
    print("to fetch", len(todo), "bytes", sum(r["size"] or 0 for r in todo), file=sys.stderr, flush=True)
    with open(out, "a") as f, ThreadPoolExecutor(threads) as ex:
        futs = {ex.submit(fetch, r["path"], max_bytes): r for r in todo}
        for i, fu in enumerate(futs):
            r = futs[fu]
            text, trunc = fu.result()
            f.write(json.dumps({"path": r["path"], "size": r["size"], "text": text, "truncated": trunc}) + "\n")
            if i % 500 == 0:
                print(i, file=sys.stderr, flush=True)
                f.flush()


if __name__ == "__main__":
    main()
