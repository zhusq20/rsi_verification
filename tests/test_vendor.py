"""The vendored VerifierBench runtime is byte-identical to its MANIFEST.json, and the manifest is pinned."""
import hashlib
import json

from rsiv import paths

MANIFEST_SHA256 = "157f7fda12abf0d2b59ed39e7fd425857471459724264d28e65271fdeabf7e67"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def test_manifest_is_pinned():
    assert _sha((paths.VENDOR_RUNTIME / "MANIFEST.json").read_bytes()) == MANIFEST_SHA256


def test_every_listed_file_matches_its_hash_and_size():
    files = json.loads((paths.VENDOR_RUNTIME / "MANIFEST.json").read_text("utf-8"))["files"]
    assert files
    bad = []
    for f in files:
        b = (paths.VENDOR_RUNTIME / f["path"]).read_bytes()
        if len(b) != f["bytes"] or _sha(b) != f["sha256"]:
            bad.append(f["path"])
    assert bad == []


def test_no_unlisted_files():
    listed = {f["path"] for f in json.loads((paths.VENDOR_RUNTIME / "MANIFEST.json").read_text("utf-8"))["files"]}
    actual = {p.relative_to(paths.VENDOR_RUNTIME).as_posix() for p in paths.VENDOR_RUNTIME.rglob("*")
              if p.is_file() and "__pycache__" not in p.parts}
    assert actual - listed == {"MANIFEST.json"}
    assert listed - actual == set()
