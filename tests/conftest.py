import shutil

import pytest

from rsiv import paths


@pytest.fixture(scope="session")
def hf_dir():
    return paths.DATA_DIR / "hf"


def pytest_collection_modifyitems(config, items):
    skip_data = pytest.mark.skip(reason="dataset not downloaded")
    skip_bwrap = pytest.mark.skip(reason="bwrap not available")
    have_data = (paths.DATA_DIR / "hf/data/tasks.parquet").exists()
    have_bwrap = shutil.which("bwrap") is not None
    for item in items:
        if "needs_data" in item.keywords and not have_data:
            item.add_marker(skip_data)
        if "needs_bwrap" in item.keywords and not have_bwrap:
            item.add_marker(skip_bwrap)


@pytest.fixture(scope="session")
def tasks(hf_dir):
    from rsiv.data.vb_dataset import load_tasks
    return load_tasks(hf_dir)


@pytest.fixture(scope="session")
def cands(hf_dir):
    from rsiv.data.candidates import load_candidates
    return load_candidates(hf_dir)


@pytest.fixture(scope="session")
def cfg():
    import yaml
    return yaml.safe_load((paths.REPO / "configs/exp_a.yaml").read_text())


@pytest.fixture(scope="session")
def views():
    """The production views dir (read-only in tests).

    Deliberately not a /tmp copy: the isolation probe must target the real labels path
    under a deny root, and the sandbox hides any /tmp copy behind its own tmpfs anyway.
    """
    v = paths.DATA_DIR / "views"
    if not v.is_dir():
        pytest.skip(f"views not built at {v}; run `python -m rsiv.data.prepare`")
    return v


@pytest.fixture(scope="session")
def two_tasks(tasks):
    """First BFCL v4 and first ACEBench task by task_id."""
    return [next(t for t in tasks if t.benchmark == b) for b in ("BFCL v4", "ACEBench")]
