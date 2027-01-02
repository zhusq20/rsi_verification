"""Files for reporting late scoring cells without touching the locked training modules."""

from diagnostics import RESULTS
from factorial import NEW as ORIGINAL_ARMS
from factorial import MANIFEST as ORIGINAL_PLAN
from factorial import verify as verify_original
from freeze import PLAN, SEED
from score_replicate import ARMS as NEW_ARMS, SEEDS, verify as verify_replica

assert SEED in (42, *SEEDS)
ORIGINAL = SEED == 42
PILOT = RESULTS / "pilot-42"
REFERENCE = RESULTS / "factorial-42"
DEST = RESULTS / f"factorial-{SEED}"
MANIFEST = ORIGINAL_PLAN if ORIGINAL else PLAN
NEW = ORIGINAL_ARMS if ORIGINAL else tuple(NEW_ARMS)
verify = verify_original if ORIGINAL else verify_replica


def development_mode(panel):
    return ("controls-" if ORIGINAL else f"replica-{SEED}-") + panel
