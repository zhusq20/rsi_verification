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
    """Import a module from the vendored runtime's pipeline/ or scripts/ dir."""
    for sub in ("pipeline", "scripts"):
        p = str(VENDOR_RUNTIME / sub)
        if p not in sys.path:
            sys.path.append(p)
    return importlib.import_module(name)
