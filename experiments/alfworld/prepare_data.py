"""Fetch only the official ALFWorld text game archives and unpack matching pairs."""

import hashlib
import os
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from urllib.request import urlopen
from zipfile import ZipFile

CACHE = Path(__file__).resolve().parents[2] / "data/alfworld"
BASE = "https://github.com/alfworld/alfworld/releases/download/"


def archive(release, name, digest):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / name
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as f:
            tmp = Path(f.name)
            try:
                with urlopen(f"{BASE}{release}/{name}", timeout=60) as response:
                    shutil.copyfileobj(response, f)
                f.flush()
                verify(tmp, digest)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
    else:
        verify(path, digest)
    return ZipFile(path)


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected SHA256 for {path}")


def main():
    root = Path(os.environ["ALFWORLD_DATA"])
    root.mkdir(parents=True, exist_ok=True)
    with (
        archive(
            "0.2.2",
            "json_2.1.1_json.zip",
            "25171f16e20ad7b048c47275c45b0babf3aa1cbab29cec97387922350a9844bc",
        ) as metadata,
        archive(
            "0.4.2",
            "json_2.1.3_tw-pddl.zip",
            "5df77ea759f2211a4106082839ddbbb790f1ba4e7d097ed732cf453f72aa36cf",
        ) as games,
    ):
        count = 0
        for name in games.namelist():
            path = PurePosixPath(name)
            if path.name != "game.tw-pddl":
                continue
            if path.parts[0] != "json_2.1.1" or ".." in path.parts:
                raise ValueError(path)
            metadata.extract(str(path.with_name("traj_data.json")), root)
            games.extract(name, root)
            count += 1
    print("Extracted", count, "text games into", root)


if __name__ == "__main__":
    main()
