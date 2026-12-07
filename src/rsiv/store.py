"""Append-only run directory shared by all pipeline stages and the viewer."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path

_TABLE_RE = re.compile(r"^[a-z_]+$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def _check_table(table: str) -> None:
    if not _TABLE_RE.fullmatch(table):
        raise ValueError(f"invalid table name: {table!r}")


def _check_vid(verifier_id: str) -> None:
    if not verifier_id or "/" in verifier_id or "\0" in verifier_id or verifier_id in (".", ".."):
        raise ValueError(f"invalid verifier_id: {verifier_id!r}")


def atomic_write(path: Path, data: bytes) -> None:
    """Write `data` to `path` through an fsynced temp sibling and os.replace: never half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


class ConfigMismatch(ValueError):
    """run.json was written for another run identity; `keys` names the identity keys that differ."""

    def __init__(self, path: Path, keys: list[str]):
        self.keys = keys
        super().__init__(f"{path} was written for another run identity; differing keys: {', '.join(keys)}")


def _sha(doc: dict) -> str:
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class RunStore:
    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()
        self._repaired: set[str] = set()

    def _lock(self, table: str) -> threading.Lock:
        with self._locks_guard:
            return self._locks.setdefault(table, threading.Lock())

    def init(self, config: dict, identity: dict | None = None) -> None:
        """Write run.json once: `config` for the record, and `identity` (default: `config`) with its sha256.

        Only the identity is compared when run.json exists: ConfigMismatch names the top-level identity
        keys that differ (a run.json without an identity record matches nothing).
        """
        ident = config if identity is None else identity
        sha = _sha(ident)
        path = self.run_dir / "run.json"
        if path.exists():
            doc = json.loads(path.read_text("utf-8"))
            if doc.get("identity_sha256") == sha:
                return
            old = doc.get("identity")
            if not isinstance(old, dict):
                raise ConfigMismatch(path, ["(run.json has no identity record)"])
            raise ConfigMismatch(path, sorted(k for k in set(old) | set(ident) if old.get(k) != ident.get(k)))
        doc = {
            "config": config,
            "identity": ident,
            "identity_sha256": sha,
            "created": datetime.now(timezone.utc).isoformat(),
        }
        atomic_write(path, json.dumps(doc, ensure_ascii=False, indent=2).encode("utf-8"))

    def _table_path(self, table: str) -> Path:
        _check_table(table)
        return self.run_dir / f"{table}.jsonl"

    @staticmethod
    def _truncate_torn_tail(path: Path) -> None:
        if not path.exists():
            return
        with open(path, "r+b") as f:
            size = f.seek(0, os.SEEK_END)
            if size == 0:
                return
            pos = size
            while pos > 0:
                start = max(0, pos - 65536)
                f.seek(start)
                idx = f.read(pos - start).rfind(b"\n")
                if idx >= 0:
                    keep = start + idx + 1
                    break
                pos = start
            else:
                keep = 0
            if keep != size:
                f.truncate(keep)
                f.flush()
                os.fsync(f.fileno())

    def append(self, table: str, row: dict) -> None:
        self.append_many(table, [row])

    def append_many(self, table: str, rows: list[dict]) -> None:
        """Append `rows` with one write and one fsync, so they stay together in the table."""
        path = self._table_path(table)
        data = b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8") for row in rows)
        if not data:
            return
        with self._lock(table):
            path.parent.mkdir(parents=True, exist_ok=True)
            if table not in self._repaired:
                self._truncate_torn_tail(path)
                self._repaired.add(table)
            with open(path, "ab") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())

    def rows(self, table: str) -> list[dict]:
        path = self._table_path(table)
        if not path.exists():
            return []
        data = path.read_bytes()
        lines = data.split(b"\n")
        lines.pop()  # unterminated tail (or empty string after final newline)
        out = []
        for n, raw in enumerate(lines, 1):
            try:
                out.append(json.loads(raw.decode("utf-8")))
            except ValueError as e:
                raise ValueError(f"corrupt line {n} in table {table!r}: {e}") from e
        return out

    def _blob_path(self, sha: str) -> Path:
        return self.run_dir / "blobs" / sha[:2] / f"{sha}.txt.gz"

    def put_text(self, text: str) -> str:
        raw = text.encode("utf-8")
        sha = hashlib.sha256(raw).hexdigest()
        path = self._blob_path(sha)
        if not path.exists():
            atomic_write(path, gzip.compress(raw, mtime=0))
        return sha

    def get_text(self, sha: str) -> str:
        if not _SHA_RE.fullmatch(sha):
            raise ValueError(f"invalid sha: {sha!r}")
        path = self._blob_path(sha)
        if not path.exists():
            raise FileNotFoundError(f"no blob {sha}")
        return gzip.decompress(path.read_bytes()).decode("utf-8")

    def bundle_dir(self, verifier_id: str) -> Path:
        _check_vid(verifier_id)
        return self.run_dir / "bundles" / verifier_id

    def bundle_places(self, v: dict) -> list[Path]:
        """Where a VerifierRow's final bundle may be: its bundle_path (relative to the run dir when it is
        relative), then bundle_dir(verifier_id)/final, which still holds after the run dir was moved."""
        places = []
        if v.get("bundle_path"):
            p = Path(v["bundle_path"])
            places.append(p if p.is_absolute() else self.run_dir / p)
        places.append(self.bundle_dir(v["verifier_id"]) / "final")
        return places

    def final_bundle(self, v: dict) -> Path:
        """The first of bundle_places that is a directory, else the store's own place (then missing)."""
        places = self.bundle_places(v)
        return next((p for p in places if p.is_dir()), places[-1])

    def replay_out(self, verifier_id: str) -> Path:
        """A replay output path none of whose files (bridge.replay's out, .decisions, .log) exist."""
        _check_vid(verifier_id)
        d = self.run_dir / "replays"
        d.mkdir(parents=True, exist_ok=True)
        n = 0
        while True:
            out = d / (f"{verifier_id}.jsonl" if n == 0 else f"{verifier_id}.r{n}.jsonl")
            if not any(os.path.lexists(p) for p in (out, f"{out}.decisions", out.with_suffix(".log"))):
                return out
            n += 1
