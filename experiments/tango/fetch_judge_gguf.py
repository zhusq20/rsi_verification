"""Fetch one pinned GGUF to local disk or check a staged copy by SHA-256."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = json.loads((ROOT / "research_notes/local_judge/weights.json").read_text())


def verify(path, info):
    digest = hashlib.sha256()
    if path.stat().st_size != info["size"]:
        raise ValueError(f"Unexpected size for {path}")
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != info["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}")


def fetch(key, directory):
    info = WEIGHTS[key]
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / info["filename"]
    if path.exists():
        verify(path, info)
        return path
    url = f"https://huggingface.co/{info['repo']}/resolve/{info['revision']}/{info['remote']}"
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        staged = Path(tmp) / path.name
        with urlopen(url, timeout=120) as stream, staged.open("xb") as out:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                out.write(chunk)
        verify(staged, info)
        staged.rename(path)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=WEIGHTS)
    p.add_argument("--directory", type=Path, default=ROOT / "data/models/local_judge")
    args = p.parse_args()
    print(fetch(args.key, args.directory))
