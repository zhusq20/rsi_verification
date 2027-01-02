"""Map only the three development panels to the upstream CodeContests metadata.

No solutions are decoded. Public metadata and test column ranges are requested
at an immutable revision. Match exact whitespace-normalized descriptions before
inspecting the source of a test or any additional cases.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import struct
import tempfile
import time

import pyarrow as pa
import pyarrow.parquet as pq
import requests

from diagnostics import RESULTS, write_csv
from freeze import RUNS, SOURCE, original
from selection import records, save, read

CACHE = RUNS / "signal-validation"
REVISION = "802411c3010cb00d1b05bad57ca77365a3c699d6"
ROOT = "https://huggingface.co/datasets/deepmind/code_contests"
API = "https://huggingface.co/api/datasets/deepmind/code_contests"
DEST = RESULTS / "upstream"


def panels():
    pool, _ = original()
    xs = [
        q for q in records(RUNS / "qwen3-400/code_formation.jsonl") if q["id"] in pool
    ]
    ys = records(SOURCE / "original.jsonl")
    zs = records(RUNS / "p0-codecontests-bd01/fresh.jsonl")
    assert (len(xs), len(ys), len(zs)) == (400, 214, 256)
    data = {
        r["id"]: (name, r)
        for name, rs in (("training", xs), ("original", ys), ("supplement", zs))
        for r in rs
    }
    assert len(data) == 870
    return data


def normalize(text):
    return " ".join(text.split())


def fingerprint(text):
    return hashlib.sha256(normalize(text).encode()).hexdigest()


def retrieve(path, start, end, cache):
    if not cache.exists():
        url = f"{ROOT}/resolve/{REVISION}/{path['path']}"
        for attempt in range(4):
            try:
                with requests.get(
                    url,
                    headers={"Range": f"bytes={start}-{end - 1}"},
                    stream=True,
                    timeout=(10, 60),
                ) as r:
                    r.raise_for_status()
                    if (
                        r.status_code != 206
                        or r.headers.get("content-range")
                        != f"bytes {start}-{end - 1}/{path['size']}"
                    ):
                        raise ValueError(f"Unexpected HTTP range for {path['path']}")
                    data = r.content
                    assert len(data) == end - start
                    temp = cache.with_suffix(".part")
                    temp.write_bytes(data)
                    temp.replace(cache)
                break
            except (requests.RequestException, ValueError, AssertionError):
                if attempt == 3:
                    raise
                time.sleep(1 + 2 * attempt)
    assert cache.stat().st_size == end - start
    return cache.read_bytes()


def read_shard(index, path, fields):
    folder = CACHE / REVISION / f"{index:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    size = path["size"]

    def get(start, end):
        return retrieve(path, start, end, folder / f"{start}-{end}.bin")

    footer = get(size - 65536, size)
    assert footer[-4:] == b"PAR1"
    n = 8 + struct.unpack("<I", footer[-8:-4])[0]
    if len(footer) < n:
        footer = get(size - n, size)
    meta = pq.read_metadata(pa.BufferReader(footer))
    assert meta.num_row_groups == 1
    g = meta.row_group(0)
    ranges = []
    for i in range(g.num_columns):
        c = g.column(i)
        if c.path_in_schema.split(".")[0] in fields:
            start = c.dictionary_page_offset or c.data_page_offset
            stop = start + c.total_compressed_size
            if ranges and start - ranges[-1][1] < 16384:
                ranges[-1][1] = stop
            else:
                ranges.append([start, stop])
    with tempfile.TemporaryFile() as f:
        f.write(b"PAR1")
        f.seek(size - len(footer))
        f.write(footer)
        for a, b in ranges:
            f.seek(a)
            f.write(get(a, b))
        f.seek(0)
        pf = pq.ParquetFile(f)
        rows = pf.read(columns=fields, use_threads=False).to_pylist()
    assert len(rows) == meta.num_rows and set(fields) == set(rows[0])
    return rows


def source_files():
    CACHE.mkdir(exist_ok=True)
    meta = CACHE / "meta.json"
    if not meta.exists():
        r = requests.get(f"{API}/tree/{REVISION}/data", timeout=30)
        r.raise_for_status()
        meta.write_bytes(r.content)
    files = read(meta)
    assert len(files) == 41
    return files


def make_index(data, workers):
    meta = source_files()
    lookup = defaultdict(list)
    for k, (_, q) in data.items():
        lookup[fingerprint(q["prompt"])].append(k)

    def one(arg):
        j, path = arg
        rows = read_shard(j, path, ["name", "description", "public_tests"])
        matched = []
        for i, r in enumerate(rows):
            for key in lookup.get(fingerprint(r["description"]), []):
                assert normalize(r["description"]) == normalize(data[key][1]["prompt"])
                pairs = r["public_tests"]
                pairs = {
                    (normalize(x), normalize(y))
                    for x, y in zip(pairs["input"], pairs["output"], strict=True)
                }
                keep = {
                    (normalize(x), normalize(y)) for x, y in data[key][1]["examples"]
                }
                matched.append(
                    dict(
                        id=key,
                        panel=data[key][0],
                        shard=j,
                        row=i,
                        name=r["name"],
                        question=fingerprint(r["description"]),
                        public_same=int(keep == pairs),
                        public_subset=int(keep <= pairs),
                    )
                )
        print("public", j, len(rows), len(matched), flush=True)
        return matched

    with ThreadPoolExecutor(workers) as ex:
        result = [v for rows in ex.map(one, enumerate(meta)) for v in rows]
    save(CACHE / "index.json", result)
    counts = Counter(r["id"] for r in result)
    print(
        "matches",
        len(counts),
        "per task",
        Counter(counts.values()),
        "examples",
        Counter(r["public_same"] for r in result),
    )
    print("panels", Counter(r["panel"] for r in result))
    if result:
        write_csv(DEST / "index.csv", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    make_index(panels(), a.workers)
