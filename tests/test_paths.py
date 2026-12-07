from pathlib import Path

from rsiv import paths


def test_vendor_module_resolves_under_vendor_runtime():
    f = Path(paths.vendor_module("paper_score").__file__).resolve()
    assert paths.VENDOR_RUNTIME in f.parents
