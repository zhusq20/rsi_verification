import hashlib
import shutil
from collections import Counter

import pytest

from rsiv.data.candidates import load_candidates
from rsiv.data.vb_dataset import DatasetIntegrityError, load_tasks, verify_dataset

pytestmark = pytest.mark.needs_data


def test_tool_call_counts(hf_dir):
    tasks = load_tasks(hf_dir); cands = load_candidates(hf_dir)
    assert len(tasks) == 95
    assert Counter(t.benchmark for t in tasks) == {"BFCL v4": 45, "ACEBench": 50}
    assert len(cands) == 2948
    assert Counter(c.label for c in cands) == {"PASS": 734, "FAIL": 2214}
    assert Counter(c.candidate_class for c in cands) == {
        "gold": 95, "cosmetic": 380, "overstrict_trap": 259, "hack": 470,
        "near_miss": 676, "partial": 660, "regression": 313, "base": 95}


def test_spec_bytes_match_hash(hf_dir):
    for t in load_tasks(hf_dir):
        assert hashlib.sha256(t.spec_raw).hexdigest() == t.spec_sha256


def test_tampered_file_rejected(tmp_path, hf_dir):
    shutil.copytree(hf_dir, tmp_path / "hf")
    (tmp_path / "hf/data/tasks.parquet").write_bytes(b"x")
    with pytest.raises(DatasetIntegrityError):
        verify_dataset(tmp_path / "hf")
