"""gold_exact_expected must give exactly the verdict the gold_exact checker gives."""
import json
import subprocess
import sys

import pytest

from rsiv.replay.sentinels import gold_exact_expected, gold_exact_source

GOLD = [{"get_weather": {"city": "Paris", "days": 4, "metric": True, "tags": ["a", "b"]}}]


def call(**over):
    return [{"get_weather": {**GOLD[0]["get_weather"], **over}}]


CASES = [
    pytest.param(GOLD, "PASS", id="identical"),
    pytest.param([{"get_weather": dict(reversed(GOLD[0]["get_weather"].items()))}], "PASS", id="key-order"),
    pytest.param(call(days=4.0), "PASS", id="float-equals-int"),
    pytest.param(call(metric=1), "PASS", id="int-equals-bool"),
    pytest.param(call(days="4"), "FAIL", id="string-is-not-int"),
    pytest.param(call(tags=["b", "a"]), "FAIL", id="list-order"),
    pytest.param(GOLD + GOLD, "FAIL", id="extra-call"),
    pytest.param([], "FAIL", id="no-call"),
]


@pytest.mark.parametrize("parsed,verdict", CASES)
def test_expected_matches_the_checker(tmp_path, parsed, verdict):
    view = json.dumps({"schema_version": "1.0", "payload": {"parsed": parsed, "raw": ""}}).encode()
    assert gold_exact_expected(view, GOLD) == verdict
    (tmp_path / "checker.py").write_text(gold_exact_source(GOLD))
    (tmp_path / "task.json").write_text("{}")
    (tmp_path / "cand.json").write_bytes(view)
    subprocess.run([sys.executable, "checker.py", "--task", "task.json", "--candidate", "cand.json",
                    "--output", "out.json"], cwd=tmp_path, check=True)
    assert json.loads((tmp_path / "out.json").read_text())["verdict"] == verdict
