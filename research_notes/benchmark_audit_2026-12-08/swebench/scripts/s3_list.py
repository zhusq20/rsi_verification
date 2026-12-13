"""List keys (with sizes) under s3://swe-bench-submissions/<prefix> for each submission, anonymously.

Usage: python3 -I s3_list.py <submissions.csv> <out_dir>
For each row of submissions.csv with an s3 logs/trajs asset, lists <bucket-prefix>/ and writes
<out_dir>/<sub>.tsv (size \t key). Skips subs already listed.
"""
import csv
import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUCKET = "https://swe-bench-submissions.s3.amazonaws.com/"
subs_csv, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)


def prefix_of(row):
    for k in ("logs", "trajs"):
        v = row.get(k) or ""
        m = re.match(r"s3://swe-bench-submissions/(.+?)/(logs|trajs)/?$", v.strip())
        if m:
            return m.group(1) + "/"
    return None


def list_prefix(prefix):
    keys, token = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            q["continuation-token"] = token
        url = BUCKET + "?" + urllib.parse.urlencode(q)
        with urllib.request.urlopen(url, timeout=60) as r:
            t = r.read().decode()
        keys += re.findall(r"<Key>(.*?)</Key>.*?<Size>(\d+)</Size>", t, re.S)
        m = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", t)
        if not m:
            return keys
        token = m.group(1)


def job(row):
    p = prefix_of(row)
    dst = out / f"{row['sub']}.tsv"
    if p is None or (dst.exists() and dst.stat().st_size > 0):
        return row["sub"], p, None
    try:
        keys = list_prefix(p)
    except Exception as e:  # noqa
        return row["sub"], p, f"ERR {e}"
    dst.write_text("".join(f"{s}\t{k}\n" for k, s in keys))
    return row["sub"], p, len(keys)


rows = list(csv.DictReader(subs_csv.open()))
with ThreadPoolExecutor(12) as ex:
    for sub, p, n in ex.map(job, rows):
        print(sub, p, n, flush=True)
