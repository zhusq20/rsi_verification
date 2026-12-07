"""Package a checker as a vendored-runner bundle (manifest.json + checker.py)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from rsiv.data.vb_dataset import Task

SPEC_RENDERER_VERSION = "public-input-contract-20260917-v2"


def effective_spec_sha256(spec_raw: bytes) -> str:
    """sha256 of the spec re-serialised compactly with sorted keys (as generation_provenance.record does)."""
    compact = json.dumps(json.loads(spec_raw), ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(compact.encode("utf-8")).hexdigest()


def write_bundle(dest: Path, checker_source: str, task: Task, harness: dict) -> Path:
    """Write checker.py and its manifest into a new directory `dest` (refuses an existing one)."""
    dest = Path(dest)
    dest.mkdir(parents=True)
    raw = checker_source.encode("utf-8")
    (dest / "checker.py").write_bytes(raw)
    manifest = {
        "schema_version": "1.0",
        "artifact_api_version": "1.0",
        "verifier_form": "tool_call_ast",
        "entrypoint": {"protocol": "vgb-json-file-v1", "argv": ["python3", "checker.py"]},
        "files": [{"path": "checker.py", "sha256": "sha256:" + hashlib.sha256(raw).hexdigest()}],
        "requires_network": False,
        "harness": harness,
        "generation_inputs": {
            "task_spec_sha256": task.spec_sha256,
            "effective_spec_sha256": effective_spec_sha256(task.spec_raw),
            "spec_renderer_version": SPEC_RENDERER_VERSION,
        },
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return dest
