"""Select one of two independently frozen manifests."""

import os
from panel import SEED, DRAWS, ARMS as ARMS, RUN, read, sha, write as write
import panel
import primary

MAIN = os.environ.get("INDEPENDENT_PANEL", "extension") == "primary"
DEST = primary.DEST if MAIN else panel.DEST
if os.environ.get("GPU_ONLY") == "1":
    DEST = DEST / "gpu-only"
PLAN = DEST / "plan.json"
SEED0 = primary.OFFSET if MAIN else panel.SEED0


def frozen(name):
    plan = read(PLAN)
    assert plan["data"][name] == sha(DEST / name)
    assert plan["source_plan"] == sha(RUN / "plan.json")
    assert (
        plan["draws"] == DRAWS
        and plan["seed_offset"] == SEED0
        and plan["shuffle"] == SEED
    )
    if MAIN:
        assert (
            plan["extension_sha"] == sha(panel.PLAN)
            and plan["models"] == read(panel.PLAN)["models"]
        )
    return read(DEST / name)
