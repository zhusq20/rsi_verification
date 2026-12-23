"""Pin the seven math evaluation slices, using R-Zero's column selections."""

import hashlib
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq
import requests
from evaluation import datasets_loader as loader

SOURCES = {
    "gsm8k": (
        "openai/gsm8k",
        "740312add88f781978c0658806c59bc2815b9866",
        "main/test-00000-of-00001.parquet",
    ),
    "amc": (
        "zwhe99/amc23",
        "f9810c0439cd3c670ec885d328a2f06a87f3694a",
        "data/test-00000-of-00001.parquet",
    ),
    "minerva": (
        "zwhe99/simplerl-minerva-math",
        "647bd705ccd4bde066950b8c4afcaae5cfe73620",
        "data/test-00000-of-00001.parquet",
    ),
    "olympiad": (
        "zwhe99/simplerl-OlympiadBench",
        "d5c5a22a9e5091fd686c8c2cdf8a4236d6e2a1cd",
        "data/test-00000-of-00001.parquet",
    ),
    "aime2024": (
        "HuggingFaceH4/aime_2024",
        "2fe88a2f1091d5048c0f36abc874fb997b3dd99a",
        "data/train-00000-of-00001.parquet",
    ),
    "aime2025": (
        "yentinglin/aime_2025",
        "6f71d77b0b89b9dabe07ab466c51df33f514df7f",
        "data/train-00000-of-00001-243207c6c994e1bd.parquet",
    ),
}
ORDER = ["amc", "minerva", "math", "gsm8k", "olympiad", "aime2025", "aime2024"]
ROOT = Path(os.environ["REPO"]) / "data" / "rzero-math7"


def fetch(name):
    repo, revision, path = SOURCES[name]
    local = ROOT / f"{name}.parquet"
    if not local.exists():
        r = requests.get(
            f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}",
            timeout=90,
        )
        r.raise_for_status()
        pq.read_metadata(__import__("io").BytesIO(r.content))
        local.write_bytes(r.content)
    return repo, pq.read_table(local).to_pylist()


def main():
    ROOT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        tables = dict(pool.map(fetch, SOURCES))

    def read(repo, *args, split=None, **kwargs):
        return tables[repo] if split else {"train": tables[repo]}

    loader.load_dataset = read
    out = {}
    for name in ORDER:
        questions, answers = loader.get_dataset_handler(name).load_data()
        n = 32 if name in ("amc", "aime2024", "aime2025") else 1
        size = len(questions) // n
        assert (
            size > 0
            and questions == questions[:size] * n
            and answers == answers[:size] * n
        )
        assert len(answers) == len(questions)
        out[name] = [
            {"id": i, "question": questions[i], "answer": str(answers[i])}
            for i in range(size)
        ]
        print(name, size, n, repr(answers[0])[:125])
    (ROOT / "test.json").write_text(json.dumps(out, ensure_ascii=False))
    paths = sorted(ROOT.glob("*.parquet")) + [
        ROOT / "test.json",
        Path(os.getenv("RZERO_MATH_CSV")),
    ]
    (ROOT / "manifest.json").write_text(
        json.dumps(
            {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
