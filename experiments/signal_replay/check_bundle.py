"""Check the extracted artifact without project imports or external packages."""

import hashlib
from pathlib import Path
import re
import subprocess
import sys


def verify_tree(root):
    manifest = root / "SHA256SUMS"
    seen = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        value, rel = line.split("  ", 1)
        if len(value) != 64 or rel in seen:
            raise ValueError("Unexpected manifest line")
        seen.add(rel)
        f = root / rel
        if f.is_symlink() or not f.resolve().is_relative_to(root) or not f.is_file():
            raise ValueError(f"Missing or unsafe file {rel}")
        if hashlib.sha256(f.read_bytes()).hexdigest() != value:
            raise ValueError(f"File differs from release {rel}")
    if len(seen) < 100 or "experiments/signal_replay/verify_release.py" not in seen:
        raise ValueError("Incomplete manifest")
    for rel in seen:
        if not rel.endswith(".md"):
            continue
        doc = root / rel
        for href in re.findall(r"\]\(([^)\n]+)\)", doc.read_text(encoding="utf-8")):
            if "://" in href or href.startswith("#"):
                continue
            target = (doc.parent / href.split("#")[0]).resolve()
            if not target.is_relative_to(root) or not target.exists():
                raise ValueError(f"Broken internal link in {rel} to {href}")
    print("Matched", len(seen), "checksums.", flush=True)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    if not (root / "SHA256SUMS").exists():
        raise SystemExit("Use this script at the root of an extracted bundle.")
    verify_tree(root)
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-S",
            str(root / "experiments/signal_replay/verify_release.py"),
        ],
        check=True,
        cwd=root,
    )
