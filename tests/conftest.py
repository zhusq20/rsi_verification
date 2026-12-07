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
