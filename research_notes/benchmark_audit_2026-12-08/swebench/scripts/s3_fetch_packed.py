"""Download selected keys from the public swe-bench-submissions bucket into one JSONL per submission.

(The data disk is NFS; writing ~80k small files is slow, so contents are packed.)

Usage: python3 -I s3_fetch_packed.py <listing_dir> <out_dir> <tag> <key_regex> <max_bytes> [sub_regex] [keys_file]
  Writes <out_dir>/<tag>/<sub>.jsonl with {"key":..., "size":..., "text":...} per line.
  A submission whose JSONL already exists is skipped (delete it to refetch).
  keys_file (optional): only fetch keys listed there (one per line).
"""
import gzip
import http.client
import threading
import json
import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOST = "swe-bench-submissions.s3.amazonaws.com"
listing, out, tag = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
krx = re.compile(sys.argv[4])
maxb = int(sys.argv[5])
srx = re.compile(sys.argv[6]) if len(sys.argv) > 6 and sys.argv[6] else None
only = set(Path(sys.argv[7]).read_text().split()) if len(sys.argv) > 7 else None
(out / tag).mkdir(parents=True, exist_ok=True)


def reduce_report(t):
    """Keep only the verdict and failing tests (+ counts) of a report.json."""
    try:
        d = json.loads(t)
    except Exception:  # noqa
        return {"_unparsed": t[:2000]}
    if "resolved" not in d and len(d) == 1:
        d = next(iter(d.values()))
    r = {k: d.get(k) for k in ("resolved", "patch_is_None", "patch_exists", "patch_successfully_applied")}
    ts = d.get("tests_status") or {}
    for cat in ("FAIL_TO_PASS", "PASS_TO_PASS"):
        c = ts.get(cat) or {}
        r[cat + "_fail"] = c.get("failure", [])
        r[cat + "_n_success"] = len(c.get("success", []))
    return r


_tl = threading.local()


def get(key):
    """GET over a per-thread keep-alive HTTPS connection (much faster than one TLS handshake per key)."""
    path = "/" + urllib.parse.quote(key)
    for _ in range(4):
        c = getattr(_tl, "c", None)
        if c is None:
            c = _tl.c = http.client.HTTPSConnection(HOST, timeout=60)
        try:
            c.request("GET", path)
            r = c.getresponse()
            data = r.read()
            if r.status != 200:
                continue
            t = data.decode("utf-8", errors="replace")
            return reduce_report(t) if tag.startswith("report") else t
        except Exception:  # noqa
            _tl.c = None
    return None


tot_keys = tot_bytes = errs = big = 0
with ThreadPoolExecutor(32) as ex:
    for f in sorted(listing.glob("*.tsv")):
        sub = f.stem
        if srx and not srx.search(sub):
            continue
        dst = out / tag / (f"{sub}.jsonl.gz" if tag.startswith("traj") else f"{sub}.jsonl")
        if dst.exists():
            continue
        items = []
        for line in f.read_text().splitlines():
            size, key = line.split("\t", 1)
            if not krx.search(key) or (only is not None and key not in only):
                continue
            if int(size) > maxb:
                big += 1
                continue
            items.append((key, int(size)))
        if not items:
            continue
        texts = list(ex.map(get, [k for k, _ in items]))
        opener = (lambda p: gzip.open(p, "wt")) if tag.startswith("traj") else (lambda p: open(p, "w"))
        with opener(dst) as fh:
            for (k, s), t in zip(items, texts):
                if t is None:
                    errs += 1
                fh.write(json.dumps({"key": k, "size": s, "text" if not tag.startswith("report") else "report": t}) + "\n")
        tot_keys += len(items)
        tot_bytes += sum(s for _, s in items)
        print(f"{sub}\t{len(items)}\t{sum(s for _, s in items)/1e6:.1f}MB", flush=True)
print(f"done: {tot_keys} keys, {tot_bytes/1e6:.1f} MB, errors {errs}, skipped >max {big}")
