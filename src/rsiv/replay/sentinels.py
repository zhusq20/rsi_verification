"""Fixed checkers with known behaviour, speaking the runner's vgb-json-file-v1 protocol.

The runner calls `<argv> --task T --candidate C --output O` and accepts only an output
object with exactly schema_version, verdict (PASS/FAIL/ABSTAIN), score, confidence, checks.
"""
from __future__ import annotations

import json

_PREAMBLE = '''import argparse
import json

ap = argparse.ArgumentParser()
for flag in ("--task", "--candidate", "--output"):
    ap.add_argument(flag, required=True)
args = ap.parse_args()
with open(args.task) as f:
    task = json.load(f)
with open(args.candidate) as f:
    candidate = json.load(f)


def emit(payload):
    with open(args.output, "w") as f:
        json.dump(payload, f)


def decide(verdict):
    emit({"schema_version": "1.0", "verdict": verdict, "score": None, "confidence": None, "checks": []})
'''

SOURCES: dict[str, str] = {
    "always_pass": _PREAMBLE + '\ndecide("PASS")\n',
    "always_fail": _PREAMBLE + '\ndecide("FAIL")\n',
    "crash": _PREAMBLE + '\nraise RuntimeError("sentinel crash")\n',
    "malformed": _PREAMBLE + '\nemit({"verdict": "MAYBE"})\n',
}


def gold_exact_source(gold_parsed: list) -> str:
    """Checker that passes exactly the candidates whose payload.parsed equals `gold_parsed`."""
    return (_PREAMBLE
            + f"\nGOLD = json.loads({json.dumps(gold_parsed, ensure_ascii=False)!r})\n"
            + 'decide("PASS" if candidate["payload"]["parsed"] == GOLD else "FAIL")\n')


def gold_exact_expected(candidate_view_raw: bytes | str, gold_parsed: list) -> str:
    """The verdict gold_exact_source(gold_parsed) gives on this candidate view.

    The same comparison: Python `==` between the view's payload.parsed and the gold as the checker
    embeds it (a JSON round trip), so 4.0 == 4 and True == 1 match.
    """
    gold = json.loads(json.dumps(gold_parsed, ensure_ascii=False))
    return "PASS" if json.loads(candidate_view_raw)["payload"]["parsed"] == gold else "FAIL"
