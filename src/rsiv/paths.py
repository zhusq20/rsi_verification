"""Filesystem locations and access to the vendored VerifierBench runtime."""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("RSIV_DATA_DIR", REPO / "data" / "verifierbench"))
RUNS_DIR = Path(os.environ.get("RSIV_RUNS_DIR", REPO / "runs"))
VENDOR_ROOT = REPO / "third_party" / "verifierbench"
VENDOR_RUNTIME = VENDOR_ROOT / "runtime"


def vendor_module(name: str) -> ModuleType:
    """Import a module from the vendored runtime's pipeline/ or scripts/ dir.

    The dirs go at the front of sys.path (idempotently) so generic names cannot be shadowed.
    """
    for sub in ("pipeline", "scripts"):
        p = str(VENDOR_RUNTIME / sub)
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    return importlib.import_module(name)
