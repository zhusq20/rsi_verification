"""Download selected keys from the public swe-bench-submissions bucket (anonymous HTTPS).

Usage: python3 -I s3_fetch.py <listing_dir> <out_dir> <key_regex> <max_bytes> [sub_regex] [keys_file]
  listing_dir: output of s3_list.py (one <sub>.tsv per submission, "size\tkey")
  Saves each key to <out_dir>/<key>. Skips existing files. Prints totals.
  keys_file (optional): only fetch keys listed in this file (one per line).
"""
import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUCKET = "https://swe-bench-submissions.s3.amazonaws.com/"
listing, out = Path(sys.argv[1]), Path(sys.argv[2])
krx = re.compile(sys.argv[3])
maxb = int(sys.argv[4])
srx = re.compile(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] else None
only = set(Path(sys.argv[6]).read_text().split()) if len(sys.argv) > 6 else None

todo, skipped_big = [], 0
for f in sorted(listing.glob("*.tsv")):
    if srx and not srx.search(f.stem):
        continue
    for line in f.read_text().splitlines():
        size, key = line.split("\t", 1)
        if not krx.search(key) or (only is not None and key not in only):
            continue
        if int(size) > maxb:
            skipped_big += 1
            continue
        if ".." in key or key.startswith("/"):
            continue
        dst = out / key
        if dst.exists() and dst.stat().st_size == int(size):
            continue
        todo.append((key, int(size)))
print(f"to fetch: {len(todo)} keys, {sum(s for _, s in todo)/1e6:.1f} MB; skipped >max: {skipped_big}", flush=True)


def get(item):
    key, size = item
    dst = out / key
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = BUCKET + urllib.parse.quote(key)
    for _ in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
            dst.write_bytes(data)
            return 0
        except Exception:  # noqa
            continue
    return 1


with ThreadPoolExecutor(48) as ex:
    errs = sum(ex.map(get, todo))
print("errors:", errs)
